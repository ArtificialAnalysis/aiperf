# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop run's figures, worked out from its exported per-request records alone.

The run computes its figures by reading back the file it wrote, so anyone holding that file and the results file
gets the same figures with the same code.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import (
    AgentSpeed,
    FirstTokenWaits,
    LoopScore,
    PooledSpeed,
    SpeedCount,
)
from aiperf.common.models.run_check_models import RunCheck
from aiperf.metrics.run_checks import grade

_NANOS_PER_UNIT = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": NANOS_PER_SECOND, "sec": NANOS_PER_SECOND}  # fmt: skip


@dataclass(slots=True, frozen=True)
class RequestRow:
    """One profiling request, as profile_export.jsonl records it. Times are wall clock nanoseconds."""

    lane: int | None
    measured: bool
    """In its lane's slice after measuring started; False for a request sent for load."""
    start_ns: int
    end_ns: int
    first_token_ns: int | None
    """When the first token arrived; None when none did."""
    output_tokens: float
    """Output tokens the reply carried; 0 for a failed request."""
    failed: bool

    @classmethod
    def from_export(cls, row: dict[str, Any]) -> RequestRow | None:
        """Read one line of profile_export.jsonl; None for a request outside the profiling phase."""
        metadata, metrics = row["metadata"], row.get("metrics") or {}
        if metadata.get("benchmark_phase") != "profiling":
            return None
        failed = row.get("error") is not None
        first_token = None if failed else metrics.get("time_to_first_token")
        output = None if failed else metrics.get("output_sequence_length")
        start_ns = metadata["request_start_ns"]
        return cls(
            lane=metadata.get("slice_lane")
            if metadata.get("lane") is None
            else metadata["lane"],
            measured=not metadata.get("outside_slice", False),
            start_ns=start_ns,
            end_ns=max(metadata["request_end_ns"], start_ns),
            first_token_ns=None
            if first_token is None
            else start_ns
            + round(first_token["value"] * _NANOS_PER_UNIT[first_token["unit"]]),
            output_tokens=float(output["value"]) if output else 0.0,
            failed=failed,
        )


def read_request_rows(path: Path) -> Iterator[RequestRow]:
    """Every profiling request in a profile_export.jsonl file."""
    with path.open("rb") as file:
        for line in file:
            if line.strip() and (row := RequestRow.from_export(orjson.loads(line))):
                yield row


class _Tally:
    """Running totals for one set of requests."""

    __slots__ = ("requests", "tokens", "waiting_ns")

    def __init__(self) -> None:
        self.tokens, self.waiting_ns, self.requests = 0.0, 0.0, 0

    def add(self, tokens: float, waiting_ns: float) -> None:
        self.tokens += tokens
        self.waiting_ns += waiting_ns
        self.requests += 1

    def count(self) -> SpeedCount:
        waiting_s = self.waiting_ns / NANOS_PER_SECOND
        return SpeedCount(
            output_tokens=self.tokens,
            waiting_s=waiting_s,
            requests=self.requests,
            tokens_per_second=self.tokens / waiting_s if waiting_s > 0 else None,
        )


def tokens_inside(row: RequestRow, start_ns: int, end_ns: int) -> float:
    """The row's output tokens that fall inside [start_ns, end_ns], spreading them evenly from its first token to
    its end. Only the times the export keeps are needed for that."""
    if row.first_token_ns is None:
        return 0.0
    if row.end_ns <= row.first_token_ns:
        return row.output_tokens if start_ns <= row.first_token_ns <= end_ns else 0.0
    inside_ns = min(row.end_ns, end_ns) - max(row.first_token_ns, start_ns)
    return row.output_tokens * max(0, inside_ns) / (row.end_ns - row.first_token_ns)


def pooled_speed(
    rows: Iterable[RequestRow], window: MeasuringWindow | None
) -> PooledSpeed:
    """Pooled speed on both counts, with each lane's share.

    Slice requests only: each lane's measured requests, whole. All traffic: every request in flight inside the
    measuring window, clipped to it. When a lane has several requests in flight at once, each one's waiting counts.
    """
    slice_total, all_total = _Tally(), _Tally()
    slice_by_lane: dict[int, _Tally] = defaultdict(_Tally)
    all_by_lane: dict[int, _Tally] = defaultdict(_Tally)
    for row in rows:
        if row.measured:
            waiting_ns = row.end_ns - row.start_ns
            slice_total.add(row.output_tokens, waiting_ns)
            if row.lane is not None:
                slice_by_lane[row.lane].add(row.output_tokens, waiting_ns)
        if window is None:
            continue
        waiting_ns = min(row.end_ns, window.end_ns) - max(row.start_ns, window.start_ns)
        # A request that only touches the window's edge still counts when it lies wholly at an instant inside it.
        if waiting_ns < 0 or (waiting_ns == 0 and row.end_ns > row.start_ns):
            continue
        tokens = tokens_inside(row, window.start_ns, window.end_ns)
        all_total.add(tokens, waiting_ns)
        if row.lane is not None:
            all_by_lane[row.lane].add(tokens, waiting_ns)
    return PooledSpeed(
        slice_requests=slice_total.count(),
        all_traffic=None if window is None else all_total.count(),
        agents=[
            AgentSpeed(
                lane=lane,
                slice_requests=slice_by_lane[lane].count(),
                all_traffic=None if window is None else all_by_lane[lane].count(),
            )
            for lane in sorted(slice_by_lane.keys() | all_by_lane.keys())
        ],
    )


WAIT_FLAG_SECONDS, WAIT_INVALID_SECONDS = 300, 600


def first_token_waits(
    rows: list[RequestRow], window: MeasuringWindow | None
) -> FirstTokenWaits | None:
    """Each request's wait for a first token, by the lane that sent it.

    A lane's requests up to its first reply are left out of the limit: they carry its whole history, and go out
    with every other lane's. That is its first request, and any sent again because the one before failed.

    A request that ended with no first token is still a wait. It lasts until the lane's next first token after
    the request ended, or until sending stopped: replies that other lanes still had in flight do not lengthen it.

    None when a row names no lane, as in an export from before every row did: its lanes' first requests cannot
    be told apart.
    """
    if any(row.lane is None for row in rows):
        return None
    sending_stopped_ns = (
        window.end_ns if window else max((row.end_ns for row in rows), default=0)
    )
    by_lane: dict[int, list[RequestRow]] = defaultdict(list)
    for row in rows:
        by_lane[row.lane].append(row)
    first_waits_ns: list[int] = []
    later_waits_ns: list[int] = []
    for lane_rows in by_lane.values():
        lane_rows.sort(key=lambda row: (row.start_ns, row.end_ns))
        first_tokens_ns = sorted(
            row.first_token_ns for row in lane_rows if row.first_token_ns is not None
        )
        had_first_reply = False
        for row in lane_rows:
            if row.first_token_ns is not None:
                waited_until_ns = row.first_token_ns
            else:
                # Not one that a request sent alongside it got while this one was still waiting.
                later = bisect.bisect_left(first_tokens_ns, row.end_ns)
                waited_until_ns = (
                    first_tokens_ns[later]
                    if later < len(first_tokens_ns)
                    else max(row.end_ns, sending_stopped_ns)
                )
            (later_waits_ns if had_first_reply else first_waits_ns).append(
                max(0, waited_until_ns - row.start_ns)
            )
            had_first_reply = had_first_reply or row.first_token_ns is not None
    every_wait_ns = first_waits_ns + later_waits_ns
    return FirstTokenWaits(
        longest_s=max(every_wait_ns) / NANOS_PER_SECOND if every_wait_ns else None,
        longest_after_first_s=max(later_waits_ns) / NANOS_PER_SECOND
        if later_waits_ns
        else None,
        over_flag=sum(w > WAIT_FLAG_SECONDS * NANOS_PER_SECOND for w in later_waits_ns),
        over_invalid=sum(
            w > WAIT_INVALID_SECONDS * NANOS_PER_SECOND for w in later_waits_ns
        ),
    )


def check_first_token_wait(waits: FirstTokenWaits | None) -> RunCheck:
    """The wait limit: no request after a lane's first waits too long for its first token."""
    if waits is None:
        return unscored_checks(
            "Some requests in the export do not name the user that sent them."
        )[0]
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


def unscored_checks(why: str) -> list[RunCheck]:
    """The checks graded from the records, as unavailable, for a run whose records cannot be read."""
    return [
        RunCheck(
            name="first_token_wait",
            status=RunCheckStatus.UNAVAILABLE,
            limits=f"warn > {WAIT_FLAG_SECONDS} s, fail > {WAIT_INVALID_SECONDS} s",
            detail=why,
        )
    ]


def score_export(requests_file: Path, window: MeasuringWindow | None) -> LoopScore:
    """A run's figures and the checks graded from them, from its profile_export.jsonl and the measuring window in
    its results file."""
    rows = list(read_request_rows(requests_file))
    waits = first_token_waits(rows, window)
    return LoopScore(
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=waits,
        checks=[check_first_token_wait(waits)],
    )
