# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's checks, graded from its exported per-request records alone.

The run grades itself by reading back the file it wrote, so anyone holding that file and the results file gets the
same checks with the same code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aiperf.analysis.sweepline import throughput_sweep_line
from aiperf.analysis.sweepline_stats import compute_time_weighted_stats
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import FirstTokenWaits, LoopScore
from aiperf.common.models.run_check_models import RunCheck
from aiperf.metrics.loop_scoring import (
    WAIT_FLAG_SECONDS,
    WAIT_INVALID_SECONDS,
    RequestRow,
    first_token_waits,
    pooled_speed,
    read_request_rows,
)
from aiperf.metrics.run_checks import grade

LOOP_COMPRESSION_PCT = 80
"""A capped reply whose text zlib shrinks by more than this is a loop."""
THROUGHPUT_BIN_SECONDS = 300


def is_capped(row: RequestRow) -> bool:
    """Whether a reply ran until the output cap sent with its request."""
    return row.max_tokens is not None and row.output_tokens >= row.max_tokens


def _share(name: str, part: float, whole: float, *, warn: float, fail: float, detail: str) -> RunCheck:  # fmt: skip
    """Grade ``part`` as a percentage of ``whole``; unavailable when there is no whole."""
    value = 100 * part / whole if whole else None
    return grade(name, value, warn=warn, fail=fail, unit="%", detail=detail)


def check_output_vs_recorded(replies: list[RequestRow]) -> RunCheck:
    """Output tokens against the recorded reply lengths, summed over the replies that have a recorded length."""
    compared = [row for row in replies if row.recorded_output]
    served = sum(row.output_tokens for row in compared)
    # A recorded reply can exceed this turn's max_tokens.
    recorded = sum(
        min(row.recorded_output, row.max_tokens or row.recorded_output)
        for row in compared
    )
    detail = f"{served:,.0f} output tokens against {recorded:,.0f} recorded."
    return _share(
        "output_vs_recorded",
        served - recorded,
        recorded,
        warn=15,
        fail=30,
        detail=detail,
    )


def check_replies_at_cap(replies: list[RequestRow]) -> RunCheck:
    """Share of replies that ran until their cap."""
    capped = [row for row in replies if is_capped(row)]
    recording_capped = sum((row.recorded_output or 0) >= row.max_tokens for row in capped)  # fmt: skip
    detail = (
        f"{len(capped):,.0f} of {len(replies):,.0f} measured replies reached max_tokens; the recording reached it on "
        f"{recording_capped:,.0f} of those turns."
    )
    return _share(
        "replies_at_cap", len(capped), len(replies), warn=0.5, fail=2, detail=detail
    )


def check_output_in_capped_replies(replies: list[RequestRow]) -> RunCheck:
    """Share of output tokens that were in replies that ran until their cap."""
    output = sum(row.output_tokens for row in replies)
    capped = sum(row.output_tokens for row in replies if is_capped(row))
    detail = f"{capped:,.0f} of {output:,.0f} output tokens were in capped replies."
    return _share(
        "output_in_capped_replies", capped, output, warn=5, fail=10, detail=detail
    )


def check_looping_replies(replies: list[RequestRow]) -> RunCheck:
    """Share of replies that ran until their cap repeating themselves."""
    loops = sum(
        is_capped(row) and (row.compression_pct or 0) > LOOP_COMPRESSION_PCT
        for row in replies
    )
    detail = f"{loops:,.0f} of {len(replies):,.0f} measured replies looped."
    return _share(
        "looping_replies", loops, len(replies), warn=0, fail=0.5, detail=detail
    )


def check_throughput_collapse(
    requests: list[RequestRow],
    replies: list[RequestRow],
    window: MeasuringWindow | None,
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
    return grade("throughput_collapse", low_bins, warn=0, fail=2, unit=" bins", detail=detail)  # fmt: skip


def check_time_after_last_content(replies: list[RequestRow]) -> RunCheck:
    """Share of request time that came after the last chunk with content."""
    timed = [row for row in replies if row.content_end_ns is not None]
    request_s = sum(row.end_ns - row.start_ns for row in timed) / NANOS_PER_SECOND
    tail_s = sum(max(0, row.end_ns - row.content_end_ns) for row in timed) / NANOS_PER_SECOND  # fmt: skip
    detail = f"{tail_s:,.1f} s of {request_s:,.1f} s came after the last content chunk."
    return _share(
        "time_after_last_content", tail_s, request_s, warn=2, fail=10, detail=detail
    )


def check_prompt_vs_recorded(replies: list[RequestRow]) -> RunCheck:
    """The server's prompt token count against the recording's, summed over the requests that have both."""
    compared = [row for row in replies if row.recorded_input and row.prompt_tokens is not None]  # fmt: skip
    served = sum(row.prompt_tokens for row in compared)
    recorded = sum(row.recorded_input for row in compared)
    detail = f"{served:,.0f} prompt tokens against {recorded:,.0f} recorded."
    return _share(
        "prompt_vs_recorded",
        served - recorded,
        recorded,
        warn=3,
        fail=10,
        detail=detail,
    )


def check_failed_requests(requests: list[RequestRow]) -> RunCheck:
    """Share of requests that failed or overflowed the context, measured or not."""
    failed = sum(row.failed for row in requests)
    overflowed = sum(row.context_overflow for row in requests)
    detail = f"{failed:,.0f} of {len(requests):,.0f} requests failed, {overflowed:,.0f} on context overflow."
    return _share(
        "failed_requests", failed, len(requests), warn=0.5, fail=1, detail=detail
    )


def check_first_token_wait(waits: FirstTokenWaits | None) -> RunCheck:
    """The wait limit: no request after a lane's first reply waits too long for its first token."""
    limits = f"warn > {WAIT_FLAG_SECONDS} s, fail > {WAIT_INVALID_SECONDS} s"
    if waits is None:
        return RunCheck(
            name="first_token_wait",
            status=RunCheckStatus.UNAVAILABLE,
            limits=limits,
            detail="Some requests in the export do not name the user that sent them.",
        )
    return grade(
        "first_token_wait",
        waits.longest_after_first_s,
        warn=WAIT_FLAG_SECONDS,
        fail=WAIT_INVALID_SECONDS,
        unit=" s",
        detail="No user sent a request after its first reply."
        if waits.longest_after_first_s is None
        else f"The longest wait for a first token, after each user's first reply, was "
        f"{waits.longest_after_first_s:,.0f} s; {waits.over_flag:,} requests waited over {WAIT_FLAG_SECONDS} s and "
        f"{waits.over_invalid:,} over {WAIT_INVALID_SECONDS} s.",
    )


def request_checks(
    rows: list[RequestRow], window: MeasuringWindow | None
) -> list[RunCheck]:
    """The checks graded from the per-request records, in the order they are shown.

    Most grade the measured replies: successful requests in their lane's slice. A request cut off by the run's own
    stop counts nowhere.
    """
    requests = [row for row in rows if not row.cancelled]
    replies = [row for row in requests if row.measured and row.replied]
    return [
        check_output_vs_recorded(replies),
        check_replies_at_cap(replies),
        check_output_in_capped_replies(replies),
        check_looping_replies(replies),
        check_throughput_collapse(requests, replies, window),
        check_time_after_last_content(replies),
        check_prompt_vs_recorded(replies),
        check_failed_requests(requests),
        check_first_token_wait(first_token_waits(rows, window)),
    ]


GRADED_FROM_RECORDS = frozenset(
    {
        "output_vs_recorded",
        "replies_at_cap",
        "output_in_capped_replies",
        "looping_replies",
        "throughput_collapse",
        "time_after_last_content",
        "prompt_vs_recorded",
        "failed_requests",
        "first_token_wait",
    }
)
"""Names of the checks that grading a saved export recomputes; any other check is carried over as the run left it.

That keeps a failed request_records: a file the run found short of records is still short when graded again.
"""


def records_missing_check(why: str) -> RunCheck:
    """A failed check for a run whose per-request records cannot be graded: its verdict cannot be vouched for."""
    return RunCheck(
        name="request_records",
        status=RunCheckStatus.FAIL,
        limits="fail when missing",
        detail=why,
    )


def score_export(requests_file: Path, window: MeasuringWindow | None) -> LoopScore:
    """A run's figures and checks, from its profile_export.jsonl and the measuring window in its results file."""
    rows = list(read_request_rows(requests_file))
    return LoopScore(
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=first_token_waits(rows, window),
        checks=request_checks(rows, window),
    )
