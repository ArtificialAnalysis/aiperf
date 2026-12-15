# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's checks, graded from its exported per-request records alone.

The run grades itself by reading back the file it wrote, so anyone holding that file and the results file gets the
same checks with the same code. Each check's levels come from the model's settings file.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aiperf.analysis.sweepline import throughput_sweep_line
from aiperf.analysis.sweepline_stats import compute_time_weighted_stats
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import (
    Fairness,
    FirstTokenWaits,
    LoopScore,
)
from aiperf.common.models.record_models import reply_capped
from aiperf.common.models.run_check_models import CheckLevels, RunCheck
from aiperf.common.server_reports import DECLARED
from aiperf.metrics.loop_fairness import LEAST_REQUESTS, fairness
from aiperf.metrics.loop_figures import request_figures
from aiperf.metrics.loop_scoring import (
    WAIT_LEVELS,
    OutputArrivals,
    RequestRow,
    first_token_waits,
    pooled_speed,
    read_request_rows,
    server_silence,
    waiting_inside,
    window_throughput,
)

if TYPE_CHECKING:
    from aiperf.common.scenario.model_settings import ModelSettings

SLICE_REPLIES = "measured replies"
ALL_TRAFFIC_REPLIES = "replies in flight while measuring"

LOOP_COMPRESSION_PCT = 80
"""A capped reply whose text zlib shrinks by more than this is a loop."""
FINISH_REASON_ODD_PCT = 0.5
"""The share of replies that may lack a finish reason before the checks that read it are not graded on the rest."""
THROUGHPUT_BIN_SECONDS = 300
COLLAPSE_FLAG_SHARE = 0.6
"""A bin whose output for each request in flight is under this share of the median bin's is a low bin, and a flag.

The run is invalid by its bins under half the median, as before: a flag may come too often, a failure may not.
"""
SETTLING_LIMIT_SECONDS = 900
"""The most of the start of measuring that the throughput bins leave out as settling time."""
BURST_MIN_TOKENS = 256
BURST_TOKENS_PER_SECOND = 5000
"""A reply of BURST_MIN_TOKENS or more that arrives faster than this was held back and sent at once."""

# Only four checks flag: a fall in speed, a lost cache, failed requests and reply length. More flags hide those.
DEFAULT_LEVELS: dict[str, CheckLevels] = {
    "output_vs_recorded": CheckLevels(flag_below=-15, flag_above=15, invalid_below=-20, invalid_above=30),
    "replies_at_cap": CheckLevels(invalid_above=1, min_count=3),
    "output_in_capped_replies": CheckLevels(invalid_above=10, min_count=3),
    "looping_replies": CheckLevels(invalid_above=0.5),
    "throughput_collapse": CheckLevels(flag_above=0, invalid_above=2),
    # Reported, not graded: waiting runs to the end of the stream, so a stream held open already costs speed.
    "time_after_last_content": CheckLevels(),
    "prompt_vs_recorded": CheckLevels(invalid_below=-3, invalid_above=3),
    "failed_requests": CheckLevels(flag_above=0.5, invalid_above=1),
    "length_refusals": CheckLevels(invalid_above=0),
    "cache_misses": CheckLevels(flag_above=5),
    "first_token_wait": WAIT_LEVELS,
    "fairness": CheckLevels(invalid_below=90),
    "burst_delivery": CheckLevels(invalid_above=50),
    # Only a model known to reason has a floor: its settings file states it.
    "reasoning_share": CheckLevels(),
    # Only a dataset known to call tools has a floor: its model's settings file states it.
    "tool_call_share": CheckLevels(),
    "completion": CheckLevels(invalid_above=0),
}  # fmt: skip
"""The levels of each check graded from the records, for a model whose settings file states none."""

GRADED_FROM_RECORDS = frozenset(DEFAULT_LEVELS)
"""Names of the checks that grading a saved export recomputes; any other check is carried over as the run left it.

That keeps a failed request_records: a file the run found short of records is still short when graded again.
"""


CHECKS_THAT_READ: dict[str, tuple[str, ...]] = {
    "cached_tokens": ("cache_misses",),
    "reasoning_tokens": ("reasoning_share",),
    "prompt_tokens": ("prompt_vs_recorded",),
    "finish_reasons": ("replies_at_cap", "tool_call_share"),
}
"""The checks that fail when the server leaves out what they read, by what a server may declare it cannot report."""


def without_requiring(
    levels: dict[str, CheckLevels], reports: Iterable[str]
) -> dict[str, CheckLevels]:
    """The levels, with the checks that read these reports flagged for their absence instead of failed."""
    lifted = {check for report in reports for check in CHECKS_THAT_READ.get(report, ())}
    return {
        name: level.model_copy(update={"field_required": False})
        if name in lifted
        else level
        for name, level in levels.items()
    }


def _say_declared(checks: list[RunCheck], declared: Iterable[str]) -> list[RunCheck]:
    """The checks, with the declaration named on each that has nothing to grade because of it."""
    excused = {check for report in declared for check in CHECKS_THAT_READ.get(report, ())}  # fmt: skip
    return [
        check.model_copy(update={"detail": f"{check.detail} {DECLARED}"})
        if check.name in excused and check.status == NOT_REPORTED
        else check
        for check in checks
    ]


def levels_for(settings: ModelSettings | None) -> dict[str, CheckLevels]:
    """A model's levels: the ones its settings file states, over the ones the client ships with."""
    stated = settings.checks if settings else {}
    unknown = sorted(stated.keys() - DEFAULT_LEVELS.keys())
    if unknown:
        raise ValueError(
            f"The settings of {settings.model} give levels for checks that do not exist: {', '.join(unknown)}"
        )
    return {**DEFAULT_LEVELS, **stated}


def is_capped(row: RequestRow) -> bool:
    """Whether a reply ran until a cap: the server says so, or it reached the cap sent with its request."""
    return reply_capped(row.output_tokens, row.max_tokens, row.finish_reason)


NOT_REPORTED, NOT_APPLICABLE = (
    RunCheckStatus.NOT_REPORTED,
    RunCheckStatus.NOT_APPLICABLE,
)


def _graded(name: str, value: float | None, levels: CheckLevels, *, unit: str, detail: str, counted: int | None = None, missing: RunCheckStatus = NOT_APPLICABLE) -> RunCheck:  # fmt: skip
    """Grade a value against a check's levels.

    With no value the check is ``missing``: not applicable, or not reported when the server left out the field it
    reads. Passed when the check counts fewer than its minimum.
    """
    if value is None:
        status = _unreported(levels) if missing == NOT_REPORTED else missing
    elif counted is not None and counted < levels.min_count:
        status = RunCheckStatus.OK
        if counted:
            detail += f" Not graded: fewer than {levels.min_count} capped replies."
    else:
        status = levels.status(value)
    return RunCheck(
        name=name,
        status=status,
        value=value,
        limits=levels.in_words(unit),
        detail=detail,
    )


def _unreported(levels: CheckLevels) -> RunCheckStatus:
    """A field the server left out is a flag, and invalid where the model's settings require the field."""
    return RunCheckStatus.FAIL if levels.field_required else NOT_REPORTED


def _share(name: str, part: float, whole: float, levels: CheckLevels, *, detail: str, counted: int | None = None, missing: RunCheckStatus = NOT_APPLICABLE) -> RunCheck:  # fmt: skip
    """Grade ``part`` as a percentage of ``whole``; missing when there is no whole."""
    value = 100 * part / whole if whole else None
    return _graded(name, value, levels, unit="%", detail=detail, counted=counted, missing=missing)  # fmt: skip


def check_output_vs_recorded(
    replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """Output tokens against the recorded reply lengths, summed over the replies that have a recorded length."""
    compared = [row for row in replies if row.recorded_output]
    served = sum(row.output_tokens for row in compared)
    # A recorded reply can exceed this turn's max_tokens.
    recorded = sum(
        min(row.recorded_output, row.max_tokens or row.recorded_output)
        for row in compared
    )
    detail = f"{served:,.0f} output tokens against {recorded:,.0f} recorded."
    return _share("output_vs_recorded", served - recorded, recorded, levels, detail=detail)  # fmt: skip


def check_replies_at_cap(
    replies: list[RequestRow], levels: CheckLevels, noun: str = SLICE_REPLIES
) -> RunCheck:
    """Share of replies that ran until their cap. Where a few replies carry no finish reason, each counts as capped:
    leaving the reason out of the replies it cut must not hide them from a limit smaller than that allowance."""
    capped = [row for row in replies if is_capped(row)]
    unsaid = [row for row in replies if row.finish_reason is None and not is_capped(row)]  # fmt: skip
    if not _few_lack_a_finish_reason(replies):
        unsaid = []
    recording_capped = sum(
        row.max_tokens is not None and (row.recorded_output or 0) >= row.max_tokens
        for row in capped
    )
    detail = (
        f"{len(capped):,.0f} of {len(replies):,.0f} {noun} ran until their cap; the recording reached it "
        f"on {recording_capped:,.0f} of those turns.{_cut_by_the_server(capped)}"
    )
    if unsaid:
        detail += (
            f" {len(unsaid):,} more carried no finish reason, and count as capped."
        )
    cut = len(capped) + len(unsaid)
    check = _share("replies_at_cap", cut, len(replies), levels, detail=detail, counted=cut)  # fmt: skip
    return _needing_finish_reasons(check, replies, levels)


def _cut_by_the_server(capped: list[RequestRow]) -> str:
    """What to say of capped replies that stopped below the cap their request asked for.

    The server ended them for length before the request's own cap. An output limit of its own shows as many
    replies of one length. The end of its context shows as many replies whose prompt and reply together come to
    one number of tokens, each reply of another length.
    """
    below = [
        row
        for row in capped
        if row.max_tokens is not None and row.output_tokens < row.max_tokens
    ]
    if not below:
        return ""
    said = f" {len(below):,.0f} stopped below the cap their request asked for"
    tokens, same_length = Counter(row.output_tokens for row in below).most_common(1)[0]
    totals = Counter(
        row.prompt_tokens + row.output_tokens
        for row in below
        if row.prompt_tokens is not None
    )
    total, same_total = totals.most_common(1)[0] if totals else (0, 0)
    # Two replies of one length can meet by chance on a server that cuts at its context's end, and the other way
    # round: the sign that more replies share is the one to name, and neither when they share both alike.
    if same_length > max(same_total, 1):
        return (
            f"{said}, {same_length:,.0f} of them at exactly {tokens:,.0f} tokens: the server cut them, with an "
            "output limit of its own."
        )
    if same_total > max(same_length, 1):
        return (
            f"{said}, {same_total:,.0f} of them where prompt and reply together came to exactly {total:,.0f} "
            "tokens: the server cut them at the end of its context."
        )
    return f"{said}: the server cut them, with an output limit of its own or at the end of its context."


def check_output_in_capped_replies(
    replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """Share of output tokens that were in replies that ran until their cap."""
    capped = [row for row in replies if is_capped(row)]
    output = sum(row.output_tokens for row in replies)
    capped_output = sum(row.output_tokens for row in capped)
    detail = (
        f"{capped_output:,.0f} of {output:,.0f} output tokens were in capped replies."
    )
    check = _share("output_in_capped_replies", capped_output, output, levels, detail=detail, counted=len(capped))  # fmt: skip
    return _needing_finish_reasons(check, replies, levels)


def _at_least_unreported(check: RunCheck, levels: CheckLevels, note: str) -> RunCheck:
    """The check, when some replies lack a field it reads: not reported, or failed where the model's settings
    require the field. A check that already warns or fails keeps the worse of the two. The note says what is
    missing."""
    # A check that a model's settings leave with no level flags nothing, a missing field included.
    if not levels.grades:
        return check
    unreported = _unreported(levels)
    keeps_its_own = check.status == RunCheckStatus.FAIL or (
        check.status == RunCheckStatus.WARN and unreported != RunCheckStatus.FAIL
    )
    status = check.status if keeps_its_own else unreported
    return check.model_copy(
        update={"status": status, "detail": f"{check.detail} {note}"}
    )


def _needing_finish_reasons(
    check: RunCheck, replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """A cap check, as not reported when any reply carried no finish reason.

    The finish reason is how a cap the server applied below the one sent shows. A reply with none, which stopped
    under the cap sent, counts as not capped; so one finish reason among many replies must not pass the check.
    """
    missing = sum(row.finish_reason is None for row in replies)
    if not missing:
        return check
    note = (
        f"{missing:,} of {len(replies):,} replies carried no finish reason, so a cap the server applied itself "
        "would not show on them."
    )
    # A few odd replies among thousands are no server that leaves the field out. replies_at_cap counts them as capped.
    if _few_lack_a_finish_reason(replies):
        return check.model_copy(update={"detail": f"{check.detail} {note}"})
    return _at_least_unreported(check, levels, note)


def _few_lack_a_finish_reason(replies: list[RequestRow]) -> bool:
    missing = sum(row.finish_reason is None for row in replies)
    return 0 < 100 * missing <= FINISH_REASON_ODD_PCT * len(replies)


def check_looping_replies(
    replies: list[RequestRow], levels: CheckLevels, noun: str = SLICE_REPLIES
) -> RunCheck:
    """Share of replies that ran until their cap repeating themselves."""
    capped = [row for row in replies if is_capped(row)]
    loops = sum((row.compression_pct or 0) > LOOP_COMPRESSION_PCT for row in capped)
    detail = f"{loops:,.0f} of {len(replies):,.0f} {noun} looped."
    check = _share("looping_replies", loops, len(replies), levels, detail=detail)
    # A capped reply with no figure had no text to compress, or comes from a file written before the figure was.
    unchecked = sum(row.compression_pct is None for row in capped)
    if unchecked:
        note = (
            f"{unchecked:,} of {len(capped):,} capped replies carry no compression figure, so they could not be "
            "checked."
        )
        check = _at_least_unreported(check, levels, note)
    return _needing_finish_reasons(check, replies, levels)


def _settling_spans(
    requests: list[RequestRow],
    replies: list[RequestRow],
    start_ns: int,
    end_ns: int,
    *,
    first_replies_ns: int | None = None,
) -> tuple[list[tuple[int, int]], bool]:
    """The settling time, as spans in order and apart, from ``start_ns`` to SETTLING_LIMIT_SECONDS after it or to
    ``end_ns``, whichever is sooner; and whether it is all of that because a lane had no measured reply. It is the
    time in which the run's output cannot be held against the rest:

    - some lane's first measured reply was on its way, from its request's start to its end. A lane's first measured
      reply is the one that started earliest;
    - or fewer than half the lanes had yet sent a measured request: with most lanes still in a recorded pause,
      under half the usual output is no collapse.

    A lane in a recorded pause is not waiting for the server: the time before its first measured request goes out
    is not settling by that alone. A lane with measured requests and no measured reply makes it the whole span,
    unless the server refused every one of them as too long, which is no wait for a reply. An older export whose
    rows name no lane cannot tell its users apart, so nothing is left out of it, as before this time was left out
    at all.

    ``first_replies_ns``: when every lane had had its first reply, in a run that says so. Measuring then starts a
    margin later, and the lanes have settled, or not, since the first replies: the settling time is counted from
    there, over every request sent since, measured or not. A lane's ordinary reply at the start of measuring is
    then no settling, and with a margin of 10 minutes at most 5 minutes of measuring can be left out.
    """
    if any(row.lane is None for row in requests):
        return [], False
    if first_replies_ns is None:
        anchor_ns = start_ns
        sent = [row for row in requests if row.measured]
    else:
        anchor_ns = min(first_replies_ns, start_ns)
        sent = [row for row in requests if row.start_ns >= anchor_ns]
        replies = [row for row in sent if row.replied and not row.failed]
    limit_ns = min(anchor_ns + SETTLING_LIMIT_SECONDS * NANOS_PER_SECOND, end_ns)
    first_reply: dict[int | None, RequestRow] = {}
    for row in sorted(replies, key=lambda row: (row.start_ns, row.end_ns)):
        first_reply.setdefault(row.lane, row)
    if any(not row.context_overflow and row.lane not in first_reply for row in sent):
        return ([(start_ns, limit_ns)] if limit_ns > start_ns else []), True
    waits = [(row.start_ns, row.end_ns) for row in first_reply.values()]
    spans: list[tuple[int, int]] = []
    for from_ns, to_ns in sorted(
        (max(from_ns, start_ns), min(to_ns, limit_ns))
        for from_ns, to_ns in [
            *waits,
            (start_ns, _half_the_lanes_sending_ns(sent, start_ns)),
        ]
    ):
        if to_ns <= from_ns:
            continue
        if spans and from_ns <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], to_ns))
        else:
            spans.append((from_ns, to_ns))
    return spans, False


def _half_the_lanes_sending_ns(sent: list[RequestRow], start_ns: int) -> int:
    """When half the lanes among ``sent`` had sent their first of those requests; ``start_ns`` with none."""
    first_sent: dict[int | None, int] = {}
    for row in sent:
        first_sent[row.lane] = min(row.start_ns, first_sent.get(row.lane, row.start_ns))
    if not first_sent:
        return start_ns
    return sorted(first_sent.values())[(len(first_sent) - 1) // 2]


def _outside(from_ns: int, to_ns: int, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:  # fmt: skip
    """The parts of ``from_ns`` to ``to_ns`` that none of the spans covers; the spans are in order and apart."""
    left, at_ns = [], from_ns
    for span_from, span_to in spans:
        if span_to <= at_ns or span_from >= to_ns:
            continue
        if span_from > at_ns:
            left.append((at_ns, span_from))
        at_ns = span_to
    if at_ns < to_ns:
        left.append((at_ns, to_ns))
    return left


def _counted_bins(start_ns: int, bin_count: int, settling: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:  # fmt: skip
    """The 5-minute bins from ``start_ns`` that the check counts, each as the spans its rate is taken over.

    A bin is taken over what the settling time leaves of it, when that is at least half a bin, and is not counted
    otherwise.
    """
    bin_ns = THROUGHPUT_BIN_SECONDS * NANOS_PER_SECOND
    bins = [
        _outside(start_ns + i * bin_ns, start_ns + (i + 1) * bin_ns, settling)
        for i in range(bin_count)
    ]
    return [left for left in bins if 2 * sum(to_ns - from_ns for from_ns, to_ns in left) >= bin_ns]  # fmt: skip


def _left_out(settling: list[tuple[int, int]], *, no_reply: bool, bins: tuple[int, int], since_first_replies: bool = False) -> str:  # fmt: skip
    """What the check's detail says of the settling time; nothing when none was left out.

    ``no_reply``: all of it was left out because a user had no measured reply. ``bins``: how many are not counted,
    and how many there are.
    """
    left_out_ns = sum(to_ns - from_ns for from_ns, to_ns in settling)
    if not left_out_ns:
        return ""
    seconds = f"{left_out_ns / NANOS_PER_SECOND:.3g} s"
    if since_first_replies and no_reply:
        note = (
            f" The first {seconds} of measuring were left out, all the check may leave out: some user had sent "
            "requests since the first replies and had no reply to any."
        )
    elif since_first_replies:
        note = (
            f" {seconds} of measuring were left out, within {SETTLING_LIMIT_SECONDS} s of the first replies: the "
            "time in which some user's first reply since then was still on its way."
        )
    elif no_reply:
        note = (
            f" The first {seconds} of measuring were left out, all the check may leave out: some user had sent "
            "measured requests and had no reply to any."
        )
    else:
        note = (
            f" {seconds} of measuring were left out, within its first {SETTLING_LIMIT_SECONDS} s: the time in "
            "which some user's first measured reply was on its way, or fewer than half the users had sent a "
            "measured request."
        )
    dropped, bin_count = bins
    if dropped == 1:
        note += (
            f" 1 of the {bin_count} bins kept under half its time and is not counted."
        )
    elif dropped:
        note += f" {dropped} of the {bin_count} bins kept under half their time and are not counted."
    return note


def _output_rates(requests: list[RequestRow], bins: list[list[tuple[int, int]]]) -> np.ndarray:  # fmt: skip
    """Output tokens per nanosecond over each bin's spans, counting every reply in flight."""
    replies = np.array(
        [
            (row.first_token_ns, row.end_ns, row.output_tokens)
            for row in requests
            if row.replied and row.first_token_ns is not None
        ],
        dtype=np.float64,
    ).reshape(-1, 3)
    times, rates = throughput_sweep_line(*replies.T)

    def over(spans: list[tuple[int, int]]) -> float:
        tokens = sum(
            compute_time_weighted_stats(times, rates, from_ns, to_ns).avg
            * (to_ns - from_ns)
            for from_ns, to_ns in spans
        )
        return tokens / sum(to_ns - from_ns for from_ns, to_ns in spans)

    return np.array([over(spans) for spans in bins])


def _in_flight_ns(requests: list[RequestRow], bins: list[list[tuple[int, int]]]) -> np.ndarray:  # fmt: skip
    """Nanoseconds that requests were in flight over each bin's spans: every request, from sending to its end."""
    starts = np.array([row.start_ns for row in requests], dtype=np.int64)
    ends = np.array([row.end_ns for row in requests], dtype=np.int64)

    def over(spans: list[tuple[int, int]]) -> int:
        return sum(
            int(np.clip(np.minimum(ends, to_ns) - np.maximum(starts, from_ns), 0, None).sum())
            for from_ns, to_ns in spans
        )  # fmt: skip

    return np.array([over(spans) for spans in bins], dtype=np.float64)


def _lowest_bin(bin_rates: np.ndarray, counted: list[list[tuple[int, int]]], start_ns: int) -> str:  # fmt: skip
    """Which counted bin read lowest, how it stands to the median, and when it began.

    The count of low bins says nothing of a bin that fell to 0.65 of the median: a fault that the line does not
    catch still shows here.
    """
    median = float(np.median(bin_rates))
    if not median > 0:
        return ""
    lowest = int(np.argmin(bin_rates))
    began_s = (counted[lowest][0][0] - start_ns) / NANOS_PER_SECOND
    return (
        f" The lowest bin read {bin_rates[lowest] / median:.2f} of the median, from {began_s:,.0f} s into "
        "measuring."
    )


def _collapse_limits(levels: CheckLevels) -> str:
    """The check's two levels in words: each counts bins under its own share of the median."""
    return ", ".join(
        f"{label} > {level:g} bins under {line}"
        for label, level, line in (
            ("warn", levels.flag_above, f"{COLLAPSE_FLAG_SHARE:g} of the median"),
            ("fail", levels.invalid_above, "half the median"),
        )
        if level is not None
    )


def _collapse_not_counted(levels: CheckLevels, detail: str) -> RunCheck:
    """The check when under two bins could be counted: not applicable."""
    return RunCheck(
        name="throughput_collapse",
        status=RunCheckStatus.NOT_APPLICABLE,
        limits=_collapse_limits(levels),
        detail=detail,
    )


def _collapse_graded(low_bins: int, under_half: int, levels: CheckLevels, detail: str) -> RunCheck:  # fmt: skip
    """Grade the bins: a flag by the low bins, invalid by the bins under half the median.

    Only the upper levels apply, as in ``_collapse_limits``: a count of low bins has no lower one.
    """
    if levels.invalid_above is not None and under_half > levels.invalid_above:
        status = RunCheckStatus.FAIL
    elif levels.flag_above is not None and low_bins > levels.flag_above:
        status = RunCheckStatus.WARN
    else:
        status = RunCheckStatus.OK
    return RunCheck(
        name="throughput_collapse",
        status=status,
        value=low_bins,
        limits=_collapse_limits(levels),
        detail=detail,
    )


def _none_in_flight(bins: int) -> str:
    """What the check's detail says of bins in which no request was in flight; nothing when there was none."""
    if not bins:
        return ""
    which = "1 bin" if bins == 1 else f"{bins} bins"
    return (
        f" {which} had no request in flight and read 0: a run does not wait out idle time, so requests sent in "
        "that time were cut when the run ended and left no row."
    )


def _bins_in_flight(
    requests: list[RequestRow],
    counted: list[list[tuple[int, int]]],
    arrivals: OutputArrivals | None,
) -> tuple[np.ndarray, int]:
    """Each counted bin's output for each request in flight, and how many bins had no request in flight.

    Tokens per nanosecond of a request in flight: the bin's output over the time its requests were in flight, from
    sending to their end. A bin with no request in flight reads 0. The run skips time in which nothing is in
    flight, so such a bin held requests that were cut when the run ended and left no row: the server gave nothing.
    """
    if arrivals is None:
        rates = _output_rates(requests, counted)
    else:
        rates = np.array([arrivals.rate_over(spans) for spans in counted])
    tokens = rates * [sum(to_ns - from_ns for from_ns, to_ns in spans) for spans in counted]  # fmt: skip
    in_flight_ns = _in_flight_ns(requests, counted)
    asked = in_flight_ns > 0
    speeds = np.zeros(len(counted))
    speeds[asked] = tokens[asked] / in_flight_ns[asked]
    return speeds, int((~asked).sum())


def check_throughput_collapse(
    requests: list[RequestRow],
    replies: list[RequestRow],
    window: MeasuringWindow | None,
    levels: CheckLevels,
    *,
    arrivals: OutputArrivals | None = None,
    first_replies_ns: int | None = None,
) -> RunCheck:
    """Count 5-minute bins whose output for each request in flight is well under the median bin's.

    A bin's figure is its output over the time requests were in flight in it, from sending to their end: what
    pooled speed is, for one bin. Output alone falls when fewer users ask, as when several sit in recorded pauses at
    once; this does not. Every request counts, measured or not, replied or failed. A request that was cut when the
    run ended has no row, and so no time in flight.

    A bin under ``COLLAPSE_FLAG_SHARE`` of the median is a low bin, and the flag level applies to their number. The
    invalid level applies to the number under half the median.

    The bins cover the measuring window when the measuring time or a cancel ended it; otherwise they run from the
    first measured request's start to the last one's.

    Output is counted in the bin in which it arrived, from ``arrivals``. Without them, as for rows that come from
    no file, a reply's tokens are spread evenly from its first token to its end.

    The settling time is left out: in the first 15 minutes, the time in which some user's first measured reply was
    on its way, or fewer than half the users had sent a measured request. A user that lost its cached history
    during the held start waits for the server to read it again, and the low output of that time is not a collapse.
    """
    if window is not None and window.ended_by in ("time", "cancel"):
        start_ns, end_ns = window.start_ns, window.end_ns
    else:
        starts = [row.start_ns for row in replies]
        start_ns, end_ns = min(starts, default=0), max(starts, default=0)
    bin_ns = THROUGHPUT_BIN_SECONDS * NANOS_PER_SECOND
    # An hour's window has come out a millisecond short on a real run, by a timer firing early or a clock's step:
    # which is not known. A bin that lacks under a second still counts.
    bin_count = int((end_ns - start_ns + NANOS_PER_SECOND) // bin_ns)
    if bin_count < 2:
        return _collapse_not_counted(levels, "Measuring lasted under two 5-minute bins.")  # fmt: skip
    settling, no_reply = _settling_spans(requests, replies, start_ns, start_ns + bin_count * bin_ns, first_replies_ns=first_replies_ns)  # fmt: skip
    counted = _counted_bins(start_ns, bin_count, settling)
    left_out = _left_out(settling, no_reply=no_reply, bins=(bin_count - len(counted), bin_count), since_first_replies=first_replies_ns is not None)  # fmt: skip
    if len(counted) < 2:
        return _collapse_not_counted(levels, "Under two 5-minute bins were left to count." + left_out)  # fmt: skip
    speeds, none_in_flight = _bins_in_flight(requests, counted, arrivals)
    left_out += _none_in_flight(none_in_flight)
    median = float(np.median(speeds))
    low_bins = int((speeds < COLLAPSE_FLAG_SHARE * median).sum())
    under_half = int((speeds < 0.5 * median).sum())
    detail = (
        f"{low_bins} of {len(counted)} bins under {COLLAPSE_FLAG_SHARE:g} of the median of "
        f"{median * NANOS_PER_SECOND:,.1f} output tokens/s for each request in flight, {under_half} under half."
        + _lowest_bin(speeds, counted, start_ns)
        + left_out
    )
    return _collapse_graded(low_bins, under_half, levels, detail)


def check_time_after_last_content(
    replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """Share of request time that came after the last chunk with content."""
    timed = [row for row in replies if row.content_end_ns is not None]
    request_s = sum(row.end_ns - row.start_ns for row in timed) / NANOS_PER_SECOND
    tail_s = sum(max(0, row.end_ns - row.content_end_ns) for row in timed) / NANOS_PER_SECOND  # fmt: skip
    detail = f"{tail_s:,.1f} s of {request_s:,.1f} s came after the last content chunk."
    return _share("time_after_last_content", tail_s, request_s, levels, detail=detail)


def check_prompt_vs_recorded(
    replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """The server's prompt token count against the recording's, summed over the replies with a recorded size.

    A reply with no prompt count adds none, so a server that reports it on a few replies falls short. With no
    count on any reply, the check is not reported.
    """
    with_recorded = [row for row in replies if row.recorded_input]
    uncounted = sum(row.prompt_tokens is None for row in with_recorded)
    served = sum(row.prompt_tokens or 0 for row in with_recorded)
    recorded = sum(row.recorded_input for row in with_recorded)
    detail = f"{served:,.0f} prompt tokens against {recorded:,.0f} recorded."
    if uncounted:
        detail += f" The server reported no prompt token count on {uncounted:,.0f} of {len(with_recorded):,.0f} replies."
    if with_recorded and uncounted == len(with_recorded):
        return _graded("prompt_vs_recorded", None, levels, unit="%", detail=detail, missing=NOT_REPORTED)  # fmt: skip
    return _share("prompt_vs_recorded", served - recorded, recorded, levels, detail=detail)  # fmt: skip


def check_failed_requests(requests: list[RequestRow], levels: CheckLevels) -> RunCheck:
    """Share of requests that failed, overflowed the context or came back with no token count, measured or not.

    A reply with no token count cannot be counted in any figure or check, so it is no better than a failure.
    Counting it stops a server passing the checks on the few replies it reports usage for.
    """
    failed = sum(row.failed for row in requests)
    overflowed = sum(row.context_overflow for row in requests)
    uncounted = sum(not row.failed and not row.replied for row in requests)
    detail = (
        f"{failed + uncounted:,.0f} of {len(requests):,.0f} requests failed: {overflowed:,.0f} on context overflow, "
        f"and {uncounted:,.0f} that succeeded with no token count."
    )
    check = _share("failed_requests", failed + uncounted, len(requests), levels, detail=detail)  # fmt: skip
    if uncounted and check.status == RunCheckStatus.OK:
        # Such a reply is in no other check, so a server could keep a capped or looping reply out of them this way.
        note = "A reply with no token count is in no other check, so any one is a flag."
        check = check.model_copy(
            update={"status": RunCheckStatus.WARN, "detail": f"{detail} {note}"}
        )
    return check


def check_length_refusals(requests: list[RequestRow], levels: CheckLevels) -> RunCheck:
    """Requests the server refused as too long for its context, measured or not.

    Every request of a published dataset fits the model's context, so one refusal means the server cannot hold
    the workload. Refusing its longest requests also lets a server read faster on the rest.
    """
    if not requests:
        return _graded("length_refusals", None, levels, unit=" requests", detail="No request ended.")  # fmt: skip
    refused = sum(row.context_overflow for row in requests)
    detail = (
        f"{refused:,.0f} of {len(requests):,.0f} requests were refused as too long for the server's context."
        if refused
        else "No request was refused as too long for the server's context."
    )
    return _graded("length_refusals", refused, levels, unit=" requests", detail=detail)  # fmt: skip


def check_cache_misses(
    rows: list[RequestRow], window: MeasuringWindow | None, levels: CheckLevels
) -> RunCheck:
    """Share of follow-on turns that found under half the previous turn's prompt in the server's cache.

    A follow-on turn continues a conversation whose previous turn the same user had sent, and had answered, earlier
    in the run, with a recorded prompt no shorter than that turn's: the server has seen all of it but the newest
    part. A user's first request is none, nor is a turn whose history was rewritten, nor a main conversation picked
    up after a subagent the user began in: nothing says the server has seen those.

    Counted over the turns sent inside the measuring window, or the measured ones when the export gives no window.
    A server that loses its cache as it runs, or sends a user's turns to a replica that has not seen them, reads
    high here while every reply still looks right.
    """
    sent: dict[tuple[int | None, str | None, int], int] = {}
    follow_ons = misses = 0
    replies = False
    # Some SGLang builds leave the count out when it is zero: once a reply has carried one, none means zero.
    reported = any(row.cached_tokens is not None for row in rows if not row.failed)
    for row in sorted(rows, key=lambda row: (row.start_ns, row.end_ns)):
        if row.failed or row.turn_index is None:
            continue
        previous = sent.get((row.lane, row.conversation_id, row.turn_index - 1))
        if row.recorded_input:
            sent[(row.lane, row.conversation_id, row.turn_index)] = row.recorded_input
        counted = row.measured if window is None else window.start_ns <= row.start_ns < window.end_ns  # fmt: skip
        if not counted:
            continue
        replies = True
        if previous and row.recorded_input and row.recorded_input >= previous:
            follow_ons += 1
            misses += (row.cached_tokens or 0) < previous / 2
    if replies and not reported:
        detail = "The server reported no cached tokens, so its cache cannot be checked."
        return _graded("cache_misses", None, levels, unit="%", detail=detail, missing=NOT_REPORTED)  # fmt: skip
    detail = f"{misses:,.0f} of {follow_ons:,.0f} follow-on turns had under half the previous turn's prompt cached."
    return _share("cache_misses", misses, follow_ons, levels, detail=detail)


def check_burst_delivery(
    replies: list[RequestRow], levels: CheckLevels, noun: str = SLICE_REPLIES
) -> RunCheck:
    """Share of long replies that arrived faster than a model writes them.

    A server that holds a reply back and sends it whole shows a short wait for its first token and none between
    tokens, though the user waited for all of it. The time runs from the first token to the last chunk with content.
    """
    long = [
        row
        for row in replies
        if row.output_tokens >= BURST_MIN_TOKENS
        and row.first_token_ns is not None
        and row.content_end_ns is not None
    ]

    def arrived_at_once(row: RequestRow) -> bool:
        stream_ns = row.content_end_ns - row.first_token_ns
        return (
            stream_ns <= 0
            or row.output_tokens * NANOS_PER_SECOND / stream_ns
            > BURST_TOKENS_PER_SECOND
        )

    bursts = sum(arrived_at_once(row) for row in long)
    detail = (
        f"{bursts:,.0f} of {len(long):,.0f} {noun} of {BURST_MIN_TOKENS} tokens or more arrived faster than "
        f"{BURST_TOKENS_PER_SECOND:,} tokens/s."
    )
    return _share("burst_delivery", bursts, len(long), levels, detail=detail)


def check_reasoning_share(replies: list[RequestRow], levels: CheckLevels) -> RunCheck:
    """Reasoning tokens, by the server's count, as a share of output tokens.

    A model that reasons and is served with reasoning off, or with its reasoning not told apart from its answer,
    reads near zero and passes every other check. A reply with no reasoning count adds none, so a count on a few
    replies does not pass the floor. With no count on any reply the check is not reported for a model that has a
    floor, and does not apply to a model with none.
    """
    reported = [row for row in replies if row.reasoning_tokens is not None]
    reasoning = sum(row.reasoning_tokens for row in reported)
    output = sum(row.output_tokens for row in replies)
    detail = (
        f"{reasoning:,.0f} of {output:,.0f} output tokens were reasoning; the server reported a reasoning count "
        f"on {len(reported):,.0f} of {len(replies):,.0f} replies."
    )
    if not reported:
        missing = NOT_REPORTED if replies and levels.grades else NOT_APPLICABLE
        return _graded("reasoning_share", None, levels, unit="%", detail=detail, missing=missing)  # fmt: skip
    return _share("reasoning_share", reasoning, output, levels, detail=detail)


def check_tool_call_share(replies: list[RequestRow], levels: CheckLevels) -> RunCheck:
    """Replies that ended in a tool call, by the server's finish reason, as a share of all replies.

    A server with no parser for the model's tool calls returns them as text: every reply ends as an ordinary
    answer, and every other check passes. A reply with no finish reason counts as no tool call, so a finish reason
    on a few replies does not pass the floor. With none on any reply the check is not reported for a dataset that
    has a floor, and does not apply to one with none.
    """
    reported = [row for row in replies if row.finish_reason is not None]
    calls = sum(row.finish_reason == "tool_calls" for row in reported)
    detail = (
        f"{calls:,.0f} of {len(replies):,.0f} replies ended in a tool call; the server gave a finish reason on "
        f"{len(reported):,.0f}."
    )
    if not reported:
        missing = NOT_REPORTED if replies and levels.grades else NOT_APPLICABLE
        return _graded("tool_call_share", None, levels, unit="%", detail=detail, missing=missing)  # fmt: skip
    return _share("tool_call_share", calls, len(replies), levels, detail=detail)


def _completion(owed: list[int], completed: set[int | None], levels: CheckLevels, what: str) -> RunCheck:  # fmt: skip
    """Grade how many of the lanes owed a completed request have none."""
    if not owed:
        detail = "No user was owed a completed request."
        return _graded("completion", None, levels, unit=" users", detail=detail)
    missing = [lane for lane in owed if lane not in completed]
    detail = f"{len(owed) - len(missing):,} of {len(owed):,} {what}."
    if missing:
        shown = ", ".join(str(lane) for lane in missing[:10])
        detail += (
            f" Without one: user {shown}{' and others' if len(missing) > 10 else ''}."
        )
    return _graded("completion", len(missing), levels, unit=" users", detail=detail)


def check_completion_in_slices(
    replies: list[RequestRow], loop_run: LoopRun | None, levels: CheckLevels
) -> RunCheck:
    """Every user with a slice turn left to measure completes a measured request.

    A user's first request goes out before measuring starts, and so does one sent again because the first failed.
    A user whose slice holds no other turn has nothing to measure, and is owed nothing.
    """
    turns = loop_run and loop_run.slice_turns
    unmeasured = loop_run and loop_run.slice_turns_before_measuring
    if loop_run is None or loop_run.window is None or turns is None or unmeasured is None:  # fmt: skip
        why = "Measuring never started, or the export does not give each user's slice."
        return _graded("completion", None, levels, unit=" users", detail=why)
    owed = [lane for lane, count in enumerate(turns) if count > unmeasured[lane]]
    what = "users with a slice turn left to measure completed a measured request"
    return _completion(owed, {row.lane for row in replies}, levels, what)


def check_completion_in_window(
    rows: list[RequestRow], loop_run: LoopRun, levels: CheckLevels
) -> RunCheck:
    """Every user completes a request that was in flight inside the measuring window.

    These are the replies the turn-by-turn checks grade. One sent while measuring and still coming when it stops
    is left to finish, and counts: a user whose only reply ends a minute past the hour has completed one.
    """
    window = loop_run.window
    completed = {
        row.lane
        for row in rows
        if row.replied and waiting_inside(row, window) is not None
    }
    what = "users completed a request that was in flight inside the measuring window"
    return _completion(list(range(loop_run.lanes)), completed, levels, what)


def _writing_speed(rows: list[RequestRow]) -> float | None:
    """Output tokens a second from a reply's first token to its end, over long replies that were not held back:
    how fast this run's server writes a reply once it has started. None when no such reply was streamed."""
    tokens = stream_ns = 0.0
    for row in rows:
        if not row.replied or row.first_token_ns is None or row.output_tokens < BURST_MIN_TOKENS:  # fmt: skip
            continue
        reply_ns = row.end_ns - row.first_token_ns
        if row.output_tokens * NANOS_PER_SECOND > BURST_TOKENS_PER_SECOND * reply_ns:
            continue
        tokens += row.output_tokens
        stream_ns += reply_ns
    return tokens * NANOS_PER_SECOND / stream_ns if stream_ns else None


def _reply_after_longest_wait(waits: FirstTokenWaits, tokens_per_second: float | None) -> str:  # fmt: skip
    """What the wait check's detail says of the reply that ended the longest wait; nothing when it has none.

    A reply that arrived whole was generated before anything was sent, so its wait holds the time to write it. The
    note says how long that takes at the run's own speed: writing does not explain a wait much longer than that.
    """
    tokens, reply_s = waits.longest_after_first_reply_tokens, waits.longest_after_first_reply_s  # fmt: skip
    if tokens is None or reply_s is None:
        return ""
    took = f"{reply_s * 1000:,.0f} ms" if reply_s < 1 else f"{reply_s:,.1f} s"
    note = (
        f" The reply after the longest wait carried {tokens:,.0f} output tokens and took {took} from its first "
        "token to its end."
    )
    # As in burst_delivery: no server generates this fast, so the reply was held back and sent at once.
    if tokens >= BURST_MIN_TOKENS and tokens > BURST_TOKENS_PER_SECOND * reply_s:
        note += " That reply arrived whole, so the server had generated it before sending anything."
        note += _time_to_write(tokens, waits.longest_after_first_s, tokens_per_second)
    return note


def _time_to_write(tokens: float, wait_s: float | None, tokens_per_second: float | None) -> str:  # fmt: skip
    """Whether writing a reply that arrived whole accounts for the wait before it, at the run's own speed."""
    if not tokens_per_second or wait_s is None:
        return ""
    writing_s = tokens / tokens_per_second
    speed = f"{tokens_per_second:,.0f}" if tokens_per_second >= 10 else f"{tokens_per_second:,.1f}"  # fmt: skip
    took = f" At this run's {speed} tokens/s, writing it takes about {writing_s:,.0f} s"
    # The speed is the run's, not this reply's own, so a quarter over it still counts as the writing.
    if wait_s <= 1.25 * writing_s:
        return f"{took}, which accounts for the wait: an engine build that streams such replies would not show it."
    return f"{took}, which leaves about {wait_s - writing_s:,.0f} s of the wait that writing does not explain."


def check_first_token_wait(
    waits: FirstTokenWaits | None,
    levels: CheckLevels,
    *,
    tokens_per_second: float | None = None,
) -> RunCheck:
    """The wait limit: no request after a lane's first reply waits too long for its first token.

    ``tokens_per_second`` is how fast the run's server writes a reply, for what the detail says of a reply that
    arrived whole."""
    if waits is None:
        detail = "Some requests in the export do not name the user that sent them."
        return _graded("first_token_wait", None, levels, unit=" s", detail=detail)
    longest = waits.longest_after_first_s
    detail = (
        "No user sent a request after its first reply."
        if longest is None
        else f"The longest wait for a first token, after each user's first reply, was {longest:,.0f} s; "
        f"{waits.over_5_minutes:,} requests waited over 5 minutes and {waits.over_invalid:,} past the fail level."
        f"{_long_waits_before_measuring(waits)}"
        f"{_requests_behind_longest_wait(waits)}"
        f"{_reply_after_longest_wait(waits, tokens_per_second)}"
    )
    return _graded("first_token_wait", longest, levels, unit=" s", detail=detail)


def _long_waits_before_measuring(waits: FirstTokenWaits) -> str:
    """What to say of long waits that belong to the start: they count here, and little or not at all in the speed."""
    before = waits.over_5_minutes_sent_before_measuring
    if not before:
        return ""
    if before == waits.over_5_minutes:
        return f" {'It was' if before == 1 else 'All of them were'} sent before measuring started."
    return f" {before:,} of them {'was' if before == 1 else 'were'} sent before measuring started."


def _requests_behind_longest_wait(waits: FirstTokenWaits) -> str:
    """What to say of a longest wait that is not one request's: the request that waited got no first token."""
    behind = waits.longest_after_first_requests_without_first_token
    if behind is None:
        return ""
    if behind == 1:
        return (
            " The request that waited got no first token: its wait runs to its user's next first token, or to "
            "the end of sending."
        )
    return (
        f" That wait is not one request's: {behind:,} requests of one user in a row got no first token, and the "
        "time they were waiting adds up to it."
    )


def check_fairness(
    rows: list[RequestRow], window: MeasuringWindow | None, levels: CheckLevels
) -> RunCheck:
    """How evenly the users were served. Graded on a whole measurement only: over part of one the users' requests
    differ more by chance, and healthy runs cut to a quarter of an hour read as low as 86."""
    whole = window is not None and window.ended_by in ("time", "slices")
    served = fairness(rows, window) if whole else None
    if served is None:
        why = f"It takes two users and {LEAST_REQUESTS} requests to tell." if whole else "The run did not measure to its end."  # fmt: skip
        return _graded("fairness", None, levels, unit="", detail=why)
    detail = (
        f"{served.score:.1f} of 100 for how evenly {served.users} users were served, each user's waiting set against "
        f"what requests of similar size took on average in this run. {_furthest_user(served)}"
    )
    return _graded("fairness", served.score, levels, unit="", detail=detail)


def _furthest_user(served: Fairness) -> str:
    """The user furthest from the one in the middle, which may be the best served: a few users served much better
    than the rest lower the score as much as a few served worse."""
    if served.fastest_user_pct * served.slowest_user_pct > 100 * 100:
        return f"Furthest from the rest is user {served.fastest_user}, served {served.fastest_user_pct / 100:.1f} times as fast as the user in the middle."
    return f"Furthest from the rest is user {served.slowest_user}, served at {served.slowest_user_pct:.0f}% of the speed of the user in the middle."


def reply_checks(
    successes: list[RequestRow], levels: dict[str, CheckLevels], noun: str
) -> list[RunCheck]:
    """The checks that grade a set of successful requests turn by turn.

    They count the replies that carry an output token count. When requests succeeded and none carries one, the
    server reported no token usage, and every one of these checks is not reported. The tool-call check is the
    exception: it reads each reply's finish reason, which a server gives with or without a token count.
    """
    replies = [row for row in successes if row.replied]
    checks = [
        check_output_vs_recorded(replies, levels["output_vs_recorded"]),
        check_replies_at_cap(replies, levels["replies_at_cap"], noun),
        check_output_in_capped_replies(replies, levels["output_in_capped_replies"]),
        check_looping_replies(replies, levels["looping_replies"], noun),
        check_time_after_last_content(replies, levels["time_after_last_content"]),
        check_prompt_vs_recorded(replies, levels["prompt_vs_recorded"]),
        check_burst_delivery(replies, levels["burst_delivery"], noun),
        check_reasoning_share(replies, levels["reasoning_share"]),
    ]
    tool_calls = check_tool_call_share(successes, levels["tool_call_share"])
    if replies or not successes:
        return [*checks, tool_calls]
    without_usage = [
        _without_usage(check, levels, len(successes), noun) for check in checks
    ]
    return [*without_usage, tool_calls]


def _without_usage(
    check: RunCheck, levels: dict[str, CheckLevels], successes: int, noun: str
) -> RunCheck:
    """A check that reads token counts, as not reported: requests succeeded and none carried a token count.

    A check the model's settings give no level stays as it is: it could not have flagged the run.
    """
    if not levels[check.name].grades:
        return check
    why = f"The server reported no token usage on the {successes:,.0f} {noun}, which this check needs."
    status = _unreported(levels[check.name])
    return check.model_copy(update={"status": status, "value": None, "detail": why})


def request_checks(
    rows: list[RequestRow],
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels],
    *,
    waits: FirstTokenWaits | None,
    arrivals: OutputArrivals | None = None,
) -> list[RunCheck]:
    """The checks that make the run's verdict, in the order they are shown.

    The turn-by-turn checks and the completion rule grade every reply in flight inside the measuring window: the
    requests that pooled speed counts as all traffic, and that the throughput counts. That takes in the requests
    users send past their slices, which a server could treat differently if the verdict did not look at them. A
    request the client cancelled by --request-cancellation-rate is a failed request: the server did not have to
    answer it.

    An export that gives no measuring window has nothing to place a request in: its measured replies are graded.
    """
    window = loop_run.window if loop_run else None
    measured = [row for row in rows if row.measured and not row.failed]
    measured_replies = [row for row in measured if row.replied]
    if loop_run is None or window is None:
        successes, noun = measured, SLICE_REPLIES
        completion = check_completion_in_slices(
            measured_replies, loop_run, levels["completion"]
        )
    else:
        successes, noun = _successes_in_flight(rows, window), ALL_TRAFFIC_REPLIES
        completion = check_completion_in_window(rows, loop_run, levels["completion"])
    checks = reply_checks(successes, levels, noun)
    # The collapse check takes its span from the measured replies when no measuring time ended the window.
    collapse = check_throughput_collapse(
        rows,
        measured_replies,
        window,
        levels["throughput_collapse"],
        arrivals=arrivals,
        first_replies_ns=loop_run.first_replies_ns if loop_run else None,
    )
    # The bins count every request, so they can fail on requests sent for load: a failure stands.
    graded_low = collapse.status in (RunCheckStatus.WARN, RunCheckStatus.FAIL)
    unreported = successes and not any(row.replied for row in successes)
    if unreported and not graded_low:
        collapse = _without_usage(collapse, levels, len(successes), noun)
    checks.insert(4, collapse)
    return [
        *checks,
        check_failed_requests(rows, levels["failed_requests"]),
        check_length_refusals(rows, levels["length_refusals"]),
        check_cache_misses(rows, window, levels["cache_misses"]),
        check_first_token_wait(
            waits, levels["first_token_wait"], tokens_per_second=_writing_speed(rows)
        ),
        check_fairness(rows, window, levels["fairness"]),
        completion,
    ]


def _successes_in_flight(
    rows: list[RequestRow], window: MeasuringWindow
) -> list[RequestRow]:
    """The successful requests in flight inside the measuring window: all traffic, as pooled speed counts it."""
    return [
        row
        for row in rows
        if not row.failed and waiting_inside(row, window) is not None
    ]


def slice_checks(
    rows: list[RequestRow],
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels],
) -> list[RunCheck]:
    """The turn-by-turn checks and the completion rule, graded on the measured replies alone: each user's
    requests in its own slice, the requests that pooled speed counts as slice requests.

    They are shown beside the verdict's checks and are not part of it. Empty when measuring never started.
    """
    if loop_run is None or loop_run.window is None:
        return []
    successes = [row for row in rows if row.measured and not row.failed]
    replies = [row for row in successes if row.replied]
    return [
        *reply_checks(successes, levels, SLICE_REPLIES),
        check_completion_in_slices(replies, loop_run, levels["completion"]),
    ]


def records_missing_check(why: str) -> RunCheck:
    """A failed check for a run whose per-request records cannot be graded: its verdict cannot be vouched for."""
    return RunCheck(
        name="request_records",
        status=RunCheckStatus.FAIL,
        limits="fail when missing",
        detail=why,
    )


def with_one_records_check(
    checks: list[RunCheck], *more: RunCheck | None
) -> list[RunCheck]:
    """The checks, with every request_records check among them and in ``more`` made into one.

    A per-request file can be at fault in more than one way, and each is found in another place. A failure is
    never replaced by a lesser finding: where any of them failed, the one check fails, with each failure's detail.
    """
    found = [*checks, *(check for check in more if check is not None)]
    records = [check for check in found if check.name == "request_records"]
    rest = [check for check in checks if check.name != "request_records"]
    if not records:
        return rest
    kept = [c for c in records if c.status == RunCheckStatus.FAIL] or records
    detail = " ".join(dict.fromkeys(check.detail for check in kept))
    return [*rest, kept[0].model_copy(update={"detail": detail})]


def check_rows_all_there(read: int, counted: int | None) -> RunCheck | None:
    """A failed request_records check when the per-request file holds another number of requests than the run
    counted: a file that lost rows, or was cut short or edited later, cannot vouch for the run. None when they
    agree, or the run recorded no count.
    """
    if counted is None or read == counted:
        return None
    return records_missing_check(
        f"The per-request file holds {read:,} profiling requests, and the run counted {counted:,}."
    )


def check_rows_sound(
    rows: list[RequestRow], *, every_row_names_its_lane: bool
) -> RunCheck | None:
    """A failed request_records check when rows of the per-request file cannot be what a run wrote: a request that
    appears twice, or, from a client that names the lane on every row, a row with none. None when the rows are sound.
    """
    ids = [row.request_id for row in rows if row.request_id is not None]
    repeated = len(ids) - len(set(ids))
    unnamed = sum(row.lane is None for row in rows) if every_row_names_its_lane else 0
    faults = [
        f"{repeated:,} rows repeat a request that has another row" if repeated else "",
        f"{unnamed:,} rows do not name the user that sent them" if unnamed else "",
    ]
    if not any(faults):
        return None
    return records_missing_check(
        f"In the per-request file, {' and '.join(fault for fault in faults if fault)}."
    )


def score_export(
    requests_file: Path,
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels] | None = None,
    *,
    declared: Iterable[str] = (),
) -> LoopScore:
    """A run's figures and checks, from its profile_export.jsonl and the loop_run in its results file.

    ``declared`` is what the run declared its server unable to report, with --server-cannot-report.

    ``loop_run`` is None for a run that exported none. ``levels`` are the model's; left out, the checks use the
    levels the client ships with. A run in which no request ended wrote no profile_export.jsonl, and is graded
    on no requests.
    """
    levels = without_requiring(levels or DEFAULT_LEVELS, declared)
    window = loop_run.window if loop_run else None
    arrivals = OutputArrivals()
    rows = (
        list(read_request_rows(requests_file, arrivals))
        if requests_file.is_file()
        else []
    )
    # A file that comes with a loop_run was written by a client that names the lane on every row.
    named = loop_run is not None
    waits = first_token_waits(
        rows, window, levels["first_token_wait"], every_row_names_its_lane=named
    )
    unsound = check_rows_sound(rows, every_row_names_its_lane=named)
    return LoopScore(
        request_rows=len(rows),
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=waits,
        window_throughput=window_throughput(rows, loop_run),
        request_figures=request_figures(rows, window),
        server_silence=server_silence(rows, loop_run),
        checks=_say_declared(
            request_checks(rows, loop_run, levels, waits=waits, arrivals=arrivals),
            declared,
        )
        + ([unsound] if unsound else []),
        checks_slice_requests=slice_checks(rows, loop_run, levels),
    )
