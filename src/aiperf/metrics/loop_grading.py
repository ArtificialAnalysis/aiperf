# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's checks, graded from its exported per-request records alone.

The run grades itself by reading back the file it wrote, so anyone holding that file and the results file gets the
same checks with the same code. Each check's levels come from the model's settings file.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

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
from aiperf.common.models.run_power_models import RunPower
from aiperf.common.server_reports import DECLARED
from aiperf.metrics.loop_fairness import LEAST_REQUESTS, fairness
from aiperf.metrics.loop_figures import request_figures
from aiperf.metrics.loop_power import run_power
from aiperf.metrics.loop_scoring import (
    WAIT_LEVELS,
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

CUT_SHORT_SHARE = 0.99
"""A reply that ended for length with under this share of the cap sent was cut by a limit of the server's own.

The last hundredth allows for a server that counts a reply's tokens a little differently from the cap.
"""
FINISH_REASON_ODD_PCT = 0.5
"""The share of replies that may lack a finish reason before the check that reads it is not graded on the rest."""

DEFAULT_LEVELS: dict[str, CheckLevels] = {
    "output_vs_recorded": CheckLevels(invalid_below=-20, invalid_above=30),
    "replies_at_cap": CheckLevels(invalid_above=0.5, min_count=3),
    # Reported, not graded: waiting runs to the end of the stream, so a stream held open already costs speed.
    "time_after_last_content": CheckLevels(),
    "prompt_vs_recorded": CheckLevels(invalid_below=-1, invalid_above=1),
    "failed_requests": CheckLevels(invalid_above=1),
    "length_refusals": CheckLevels(invalid_above=0),
    "first_token_wait": WAIT_LEVELS,
    "fairness": CheckLevels(invalid_below=90),
    "completion": CheckLevels(invalid_above=0),
    "power_coverage": CheckLevels(),
}
"""The levels of each check graded from the records, for a model whose settings file states none."""

CARRIED_OVER = frozenset({"acceptance_length", "request_records"})
"""The checks that grading a saved export keeps as the run left them: it cannot work them out from the records.

That keeps a failed request_records: a file the run found short of records is still short when graded again.
"""


CHECK_THAT_READS = {
    "prompt_tokens": "prompt_vs_recorded",
    "finish_reasons": "replies_at_cap",
    "power": "power_coverage",
}
"""The check that fails when the server leaves out what it reads, by what a server may declare it cannot report."""


def without_requiring(
    levels: dict[str, CheckLevels], reports: Iterable[str]
) -> dict[str, CheckLevels]:
    """The levels, with the checks that read these reports flagged for their absence instead of failed."""
    lifted = {CHECK_THAT_READS.get(report) for report in reports}
    return {
        name: level.model_copy(update={"field_required": False})
        if name in lifted
        else level
        for name, level in levels.items()
    }


def _say_declared(checks: list[RunCheck], declared: Iterable[str]) -> list[RunCheck]:
    """The checks, with the declaration named on each that has nothing to grade because of it."""
    excused = {CHECK_THAT_READS.get(report) for report in declared}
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
    """Share of replies that ran until their cap, and whether the server cut any before it.

    The client's cap is the only limit a reply may meet. One reply cut below it means the server has an output limit
    of its own, or a context too small for the request, and that makes the run invalid.

    Where a few replies carry no finish reason, each counts as capped: leaving the reason out of the replies it cut
    must not hide them from a limit smaller than that allowance."""
    capped = [row for row in replies if is_capped(row)]
    unsaid = [row for row in replies if row.finish_reason is None and not is_capped(row)]  # fmt: skip
    if not _few_lack_a_finish_reason(replies):
        unsaid = []
    recording_capped = sum(
        row.max_tokens is not None and (row.recorded_output or 0) >= row.max_tokens
        for row in capped
    )
    below = [row for row in capped if _cut_below_its_cap(row)]
    detail = (
        f"{len(capped):,.0f} of {len(replies):,.0f} {noun} ran until their cap; the recording reached it "
        f"on {recording_capped:,.0f} of those turns.{_cut_by_the_server(below)}"
    )
    if unsaid:
        detail += (
            f" {len(unsaid):,} more carried no finish reason, and count as capped."
        )
    cut = len(capped) + len(unsaid)
    check = _share("replies_at_cap", cut, len(replies), levels, detail=detail, counted=cut)  # fmt: skip
    if levels.grades:
        limits = f"{check.limits}, fail when the server cuts any below its cap"
        status = RunCheckStatus.FAIL if below else check.status
        check = check.model_copy(update={"limits": limits, "status": status})
    return _needing_finish_reasons(check, replies, levels)


def _cut_below_its_cap(row: RequestRow) -> bool:
    """Whether the server ended a capped reply before the cap its request asked for."""
    return bool(row.max_tokens) and row.output_tokens < CUT_SHORT_SHARE * row.max_tokens


def _cut_by_the_server(below: list[RequestRow]) -> str:
    """What to say of replies that the server cut below the cap their request asked for.

    The server ended them for length before the request's own cap. An output limit of its own shows as many
    replies of one length. The end of its context shows as many replies whose prompt and reply together come to
    one number of tokens, each reply of another length.
    """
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


def _at_least_unreported(check: RunCheck, levels: CheckLevels, note: str) -> RunCheck:
    """The check, when some replies lack a field it reads: not reported, or failed where the model's settings
    require the field. A check that already fails stays failed. The note says what is missing."""
    # A check that a model's settings leave with no level flags nothing, a missing field included.
    if not levels.grades:
        return check
    failed = check.status == RunCheckStatus.FAIL
    status = check.status if failed else _unreported(levels)
    return check.model_copy(
        update={"status": status, "detail": f"{check.detail} {note}"}
    )


def _needing_finish_reasons(
    check: RunCheck, replies: list[RequestRow], levels: CheckLevels
) -> RunCheck:
    """The cap check, as not reported when any reply carried no finish reason.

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
    return _share("failed_requests", failed + uncounted, len(requests), levels, detail=detail)  # fmt: skip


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


def _reply_after_longest_wait(waits: FirstTokenWaits) -> str:
    """What the wait check's detail says of the reply that ended the longest wait; nothing when it has none.

    A long reply that came in milliseconds was generated before anything was sent, so its wait holds the time to
    write it.
    """
    tokens, reply_s = waits.longest_after_first_reply_tokens, waits.longest_after_first_reply_s  # fmt: skip
    if tokens is None or reply_s is None:
        return ""
    took = f"{reply_s * 1000:,.0f} ms" if reply_s < 1 else f"{reply_s:,.1f} s"
    return (
        f" The reply after the longest wait carried {tokens:,.0f} output tokens and took {took} from its first "
        "token to its end."
    )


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
        f"{waits.over_5_minutes:,} requests waited over 5 minutes and {waits.over_invalid:,} past the fail level."
        f"{_long_waits_before_measuring(waits)}"
        f"{_requests_behind_longest_wait(waits)}"
        f"{_reply_after_longest_wait(waits)}"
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
    server reported no token usage, and every one of these checks is not reported.
    """
    replies = [row for row in successes if row.replied]
    checks = [
        check_output_vs_recorded(replies, levels["output_vs_recorded"]),
        check_replies_at_cap(replies, levels["replies_at_cap"], noun),
        check_time_after_last_content(replies, levels["time_after_last_content"]),
        check_prompt_vs_recorded(replies, levels["prompt_vs_recorded"]),
    ]
    if replies or not successes:
        return checks
    return [_without_usage(check, levels, len(successes), noun) for check in checks]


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
    return [
        *checks,
        check_failed_requests(rows, levels["failed_requests"]),
        check_length_refusals(rows, levels["length_refusals"]),
        check_first_token_wait(waits, levels["first_token_wait"]),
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


def check_power_coverage(power: RunPower | None, levels: CheckLevels) -> RunCheck:
    """Whether the power of every GPU that serves the model is known for the time the throughput covers."""
    status, gap_s = RunCheckStatus.OK, None
    if power is None:
        status, detail = NOT_APPLICABLE, "Measuring never started."
    elif power.mean_power_w is None:
        status, detail = _unreported(levels), power.no_figure_because
    else:
        gap_s = max(gpu.longest_gap_s for gpu in power.gpus)
        detail = f"GPUs named as serving and read all through the measuring window: {len(power.gpus)}. The longest time with no new reading was {gap_s:,.0f} s."
    return RunCheck(
        name="power_coverage",
        status=status,
        value=gap_s,
        limits=levels.in_words(" s"),
        detail=detail,
    )


def score_export(
    requests_file: Path,
    loop_run: LoopRun | None,
    levels: dict[str, CheckLevels] | None = None,
    *,
    declared: Iterable[str] = (),
    telemetry_file: Path | None = None,
    serving_gpus: Collection[str] = (),
) -> LoopScore:
    """A run's figures and checks, from its profile_export.jsonl and the loop_run in its results file.

    ``declared`` is what the run declared its server unable to report, with --server-cannot-report.
    ``telemetry_file`` is the run's gpu_telemetry_export.jsonl, which its power is worked out from, and ``serving_gpus``
    the GPUs that served the model: with none named there is no throughput per megawatt.

    ``loop_run`` is None for a run that exported none. ``levels`` are the model's; left out, the checks use the
    levels the client ships with. A run in which no request ended wrote no profile_export.jsonl, and is graded
    on no requests.
    """
    levels = without_requiring(levels or DEFAULT_LEVELS, declared)
    window = loop_run.window if loop_run else None
    rows = list(read_request_rows(requests_file)) if requests_file.is_file() else []
    # A file that comes with a loop_run was written by a client that names the lane on every row.
    named = loop_run is not None
    waits = first_token_waits(
        rows, window, levels["first_token_wait"], every_row_names_its_lane=named
    )
    unsound = check_rows_sound(rows, every_row_names_its_lane=named)
    throughput = window_throughput(rows, loop_run)
    if throughput is not None:
        throughput.power = run_power(
            telemetry_file,
            loop_run,
            throughput,
            first_request_ns=min((row.start_ns for row in rows), default=None),
            serving_gpus=serving_gpus,
        )
    return LoopScore(
        request_rows=len(rows),
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=waits,
        window_throughput=throughput,
        request_figures=request_figures(rows, window),
        server_silence=server_silence(rows, loop_run),
        checks=_say_declared(
            [
                *request_checks(rows, loop_run, levels, waits=waits),
                check_power_coverage(
                    throughput.power if throughput else None, levels["power_coverage"]
                ),
            ],
            declared,
        )
        + ([unsound] if unsound else []),
        checks_slice_requests=slice_checks(rows, loop_run, levels),
    )
