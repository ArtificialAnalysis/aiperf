# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's checks, graded from its exported per-request records alone.

The run grades itself by reading back the file it wrote, so anyone holding that file and the results file gets the
same checks with the same code. Each check's levels come from the model's settings file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aiperf.analysis.sweepline import throughput_sweep_line
from aiperf.analysis.sweepline_stats import compute_time_weighted_stats
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import FirstTokenWaits, LoopScore
from aiperf.common.models.record_models import reply_capped
from aiperf.common.models.run_check_models import CheckLevels, RunCheck
from aiperf.metrics.loop_scoring import (
    WAIT_LEVELS,
    RequestRow,
    first_token_waits,
    pooled_speed,
    read_request_rows,
    window_throughput,
)

if TYPE_CHECKING:
    from aiperf.common.scenario.model_settings import ModelSettings

SLICE_REPLIES = "measured replies"
ALL_TRAFFIC_REPLIES = "replies to requests sent while measuring"

LOOP_COMPRESSION_PCT = 80
"""A capped reply whose text zlib shrinks by more than this is a loop."""
THROUGHPUT_BIN_SECONDS = 300
BURST_MIN_TOKENS = 256
BURST_TOKENS_PER_SECOND = 5000
"""A reply of BURST_MIN_TOKENS or more that arrives faster than this was held back and sent at once."""

DEFAULT_LEVELS: dict[str, CheckLevels] = {
    "output_vs_recorded": CheckLevels(flag_below=-15, flag_above=15, invalid_below=-20, invalid_above=30),
    "replies_at_cap": CheckLevels(flag_above=0.3, invalid_above=1, min_count=3),
    "output_in_capped_replies": CheckLevels(flag_above=5, invalid_above=10, min_count=3),
    "looping_replies": CheckLevels(flag_above=0, invalid_above=0.5),
    "throughput_collapse": CheckLevels(flag_above=0, invalid_above=2),
    "time_after_last_content": CheckLevels(flag_above=2, invalid_above=10),
    "prompt_vs_recorded": CheckLevels(flag_below=-1, flag_above=1, invalid_below=-3, invalid_above=3),
    "failed_requests": CheckLevels(flag_above=0.5, invalid_above=1),
    "first_token_wait": WAIT_LEVELS,
    "burst_delivery": CheckLevels(flag_above=10, invalid_above=50),
    # Only a model known to reason has a floor: its settings file states it.
    "reasoning_share": CheckLevels(),
    "completion": CheckLevels(invalid_above=0),
}  # fmt: skip
"""The levels of each check graded from the records, for a model whose settings file states none."""

GRADED_FROM_RECORDS = frozenset(DEFAULT_LEVELS)
"""Names of the checks that grading a saved export recomputes; any other check is carried over as the run left it.

That keeps a failed request_records: a file the run found short of records is still short when graded again.
"""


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
    """Share of replies that ran until their cap."""
    capped = [row for row in replies if is_capped(row)]
    recording_capped = sum(
        row.max_tokens is not None and (row.recorded_output or 0) >= row.max_tokens
        for row in capped
    )
    detail = (
        f"{len(capped):,.0f} of {len(replies):,.0f} {noun} ran until their cap; the recording reached it "
        f"on {recording_capped:,.0f} of those turns."
    )
    return _share("replies_at_cap", len(capped), len(replies), levels, detail=detail, counted=len(capped))  # fmt: skip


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
    return _share("output_in_capped_replies", capped_output, output, levels, detail=detail, counted=len(capped))  # fmt: skip


def check_looping_replies(
    replies: list[RequestRow], levels: CheckLevels, noun: str = SLICE_REPLIES
) -> RunCheck:
    """Share of replies that ran until their cap repeating themselves."""
    loops = sum(
        is_capped(row) and (row.compression_pct or 0) > LOOP_COMPRESSION_PCT
        for row in replies
    )
    detail = f"{loops:,.0f} of {len(replies):,.0f} {noun} looped."
    return _share("looping_replies", loops, len(replies), levels, detail=detail)


def check_throughput_collapse(
    requests: list[RequestRow],
    replies: list[RequestRow],
    window: MeasuringWindow | None,
    levels: CheckLevels,
) -> RunCheck:
    """Count 5-minute bins of output throughput under half the median bin.

    The bins count every reply in flight, measured or not. They cover the measuring window when the measuring time
    ended it; otherwise they run from the first measured request's start to the last one's.
    """
    if window is not None and window.ended_by == "time":
        start_ns, end_ns = window.start_ns, window.end_ns
    else:
        starts = [row.start_ns for row in replies]
        start_ns, end_ns = min(starts, default=0), max(starts, default=0)
    bin_ns = THROUGHPUT_BIN_SECONDS * NANOS_PER_SECOND
    bin_count = int((end_ns - start_ns) // bin_ns)
    low_bins, detail = None, "Measuring lasted under two 5-minute bins."
    if bin_count >= 2:
        spans = np.array(
            [
                (row.first_token_ns, row.end_ns, row.output_tokens)
                for row in requests
                if row.replied and row.first_token_ns is not None
            ],
            dtype=np.float64,
        ).reshape(-1, 3)
        times, rates = throughput_sweep_line(*spans.T)
        bin_rates = np.array(
            [
                compute_time_weighted_stats(
                    times, rates, start_ns + i * bin_ns, start_ns + (i + 1) * bin_ns
                ).avg
                for i in range(bin_count)
            ]
        )
        median = float(np.median(bin_rates))
        low_bins = int((bin_rates < 0.5 * median).sum())
        detail = (
            f"{low_bins} of {bin_count} bins under half the median of "
            f"{median * NANOS_PER_SECOND:,.0f} output tokens/s."
        )
    return _graded("throughput_collapse", low_bins, levels, unit=" bins", detail=detail)  # fmt: skip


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
    """The server's prompt token count against the recording's, summed over the requests that have both."""
    with_recorded = [row for row in replies if row.recorded_input]
    compared = [row for row in with_recorded if row.prompt_tokens is not None]
    served = sum(row.prompt_tokens for row in compared)
    recorded = sum(row.recorded_input for row in compared)
    detail = f"{served:,.0f} prompt tokens against {recorded:,.0f} recorded."
    missing = NOT_APPLICABLE
    if with_recorded and not compared:
        missing = NOT_REPORTED
        detail = (
            f"The server reported no prompt token count on the {len(with_recorded):,.0f} replies with a recorded "
            "prompt size."
        )
    return _share("prompt_vs_recorded", served - recorded, recorded, levels, detail=detail, missing=missing)  # fmt: skip


def check_failed_requests(requests: list[RequestRow], levels: CheckLevels) -> RunCheck:
    """Share of requests that failed or overflowed the context, measured or not."""
    failed = sum(row.failed for row in requests)
    overflowed = sum(row.context_overflow for row in requests)
    detail = f"{failed:,.0f} of {len(requests):,.0f} requests failed, {overflowed:,.0f} on context overflow."
    return _share("failed_requests", failed, len(requests), levels, detail=detail)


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
    """Reasoning tokens as a share of output tokens, over the replies whose server reported a reasoning count.

    A model that reasons and is served with reasoning off, or with its reasoning not told apart from its answer,
    reads near zero and passes every other check. A server that reports no count would escape the floor, so for
    a model that has one, no count is not reported; for a model with none, the check does not apply.
    """
    reported = [row for row in replies if row.reasoning_tokens is not None]
    reasoning = sum(row.reasoning_tokens for row in reported)
    output = sum(row.output_tokens for row in reported)
    detail = (
        f"{reasoning:,.0f} of {output:,.0f} output tokens were reasoning, on the {len(reported):,.0f} of "
        f"{len(replies):,.0f} replies whose server reported a reasoning count."
    )
    missing = NOT_REPORTED if replies and levels.grades else NOT_APPLICABLE
    return _share("reasoning_share", reasoning, output, levels, detail=detail, missing=missing)  # fmt: skip


def _completion(owed: list[int], completed: set[int | None], levels: CheckLevels, what: str) -> RunCheck:  # fmt: skip
    """Grade how many of the lanes owed a completed request have none."""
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
    """Every user whose slice holds two or more turns completes a measured request.

    A user's first request goes out before measuring starts, so a slice of one turn has nothing to measure.
    """
    if loop_run is None or loop_run.window is None or loop_run.slice_turns is None:
        why = "Measuring never started, or the export does not give each user's slice."
        return _graded("completion", None, levels, unit=" users", detail=why)
    owed = [lane for lane, turns in enumerate(loop_run.slice_turns) if turns >= 2]
    what = "users with 2 or more turns in their slice completed a measured request"
    return _completion(owed, {row.lane for row in replies}, levels, what)


def check_completion_in_window(
    rows: list[RequestRow], loop_run: LoopRun, levels: CheckLevels
) -> RunCheck:
    """Every user completes a request inside the measuring window."""
    window = loop_run.window
    completed = {
        row.lane
        for row in rows
        if row.replied
        and not row.cancelled
        and window.start_ns <= row.end_ns <= window.end_ns
    }
    what = "users completed a request inside the measuring window"
    return _completion(list(range(loop_run.lanes)), completed, levels, what)


def check_first_token_wait(
    waits: FirstTokenWaits | None, levels: CheckLevels
) -> RunCheck:
    """The wait limit: no request after a lane's first reply waits too long for its first token."""
    if waits is None:
        detail = "Some requests in the export do not name the user that sent them."
        return _graded("first_token_wait", None, levels, unit=" s", detail=detail)
    longest = waits.longest_after_first_s
    detail = (
        "No user sent a request after its first reply."
        if longest is None
        else f"The longest wait for a first token, after each user's first reply, was {longest:,.0f} s; "
        f"{waits.over_flag:,} requests waited past the warn level and {waits.over_invalid:,} past the fail level."
    )
    return _graded("first_token_wait", longest, levels, unit=" s", detail=detail)


def reply_checks(
    successes: list[RequestRow], levels: dict[str, CheckLevels], noun: str
) -> list[RunCheck]:
    """The checks that grade a set of successful requests turn by turn.

    They count the replies that carry an output token count. When requests succeeded and none carries one, the
    server reported no token usage, and every one of these checks is not reported.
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
    if replies or not successes:
        return checks
    why = f"The server reported no token usage on the {len(successes):,.0f} {noun}, which this check needs."
    return [
        check.model_copy(update={"status": _unreported(levels[check.name]), "detail": why})
        for check in checks
    ]  # fmt: skip


def request_checks(
    rows: list[RequestRow],
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels],
    *,
    waits: FirstTokenWaits | None,
) -> list[RunCheck]:
    """The checks that make the run's verdict, in the order they are shown.

    The turn-by-turn checks grade the measured replies: successful requests in their lane's slice. A request cut
    off by the run's own stop counts nowhere.
    """
    window = loop_run.window if loop_run else None
    requests = [row for row in rows if not row.cancelled]
    successes = [row for row in requests if row.measured and not row.failed]
    replies = [row for row in successes if row.replied]
    checks = reply_checks(successes, levels, SLICE_REPLIES)
    collapse = check_throughput_collapse(requests, replies, window, levels["throughput_collapse"])  # fmt: skip
    checks.insert(4, collapse)
    return [
        *checks,
        check_failed_requests(requests, levels["failed_requests"]),
        check_first_token_wait(waits, levels["first_token_wait"]),
        check_completion_in_slices(replies, loop_run, levels["completion"]),
    ]


def all_traffic_checks(
    rows: list[RequestRow],
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels],
) -> list[RunCheck]:
    """The turn-by-turn checks and the completion rule, graded on every request sent while measuring.

    That adds the requests users send past their slices, which a server could treat differently if no check
    looked at them. Empty when measuring never started.
    """
    window = loop_run.window if loop_run else None
    if window is None:
        return []
    successes = [
        row
        for row in rows
        if not row.failed
        and not row.cancelled
        and window.start_ns <= row.start_ns <= window.end_ns
    ]
    return [
        *reply_checks(successes, levels, ALL_TRAFFIC_REPLIES),
        check_completion_in_window(rows, loop_run, levels["completion"]),
    ]


def records_missing_check(why: str) -> RunCheck:
    """A failed check for a run whose per-request records cannot be graded: its verdict cannot be vouched for."""
    return RunCheck(
        name="request_records",
        status=RunCheckStatus.FAIL,
        limits="fail when missing",
        detail=why,
    )


def score_export(
    requests_file: Path,
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels] | None = None,
) -> LoopScore:
    """A run's figures and checks, from its profile_export.jsonl and the loop_run in its results file.

    ``loop_run`` is None for a run that exported none. ``levels`` are the model's; left out, the checks use the
    levels the client ships with.
    """
    levels = levels or DEFAULT_LEVELS
    window = loop_run.window if loop_run else None
    rows = list(read_request_rows(requests_file))
    waits = first_token_waits(rows, window, levels["first_token_wait"])
    return LoopScore(
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=waits,
        window_throughput=window_throughput(rows, loop_run),
        checks=request_checks(rows, loop_run, levels, waits=waits),
        checks_all_traffic=all_traffic_checks(rows, loop_run, levels),
    )
