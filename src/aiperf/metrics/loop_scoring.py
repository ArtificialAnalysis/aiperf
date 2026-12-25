# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop run's figures, worked out from its exported per-request records alone.

The run computes its figures by reading back the file it wrote, so anyone holding that file and the results file
gets the same figures with the same code.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.models.loop_slice_times import LoopRun
from aiperf.common.models.pooled_speed_models import (
    AgentSpeed,
    PooledSpeed,
    SpeedCount,
    WindowThroughput,
)

_NANOS_PER_UNIT = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": NANOS_PER_SECOND, "sec": NANOS_PER_SECOND}  # fmt: skip


@dataclass(slots=True, frozen=True)
class RequestRow:
    """One profiling request, as profile_export.jsonl records it. Times are wall clock nanoseconds."""

    lane: int | None
    measured: bool
    """In its lane's slice after measuring started; False for a request sent for load. The latency figures count only
    measured requests; the speed and the throughput count every request in flight in the measuring window."""
    start_ns: int
    end_ns: int
    first_token_ns: int | None
    """When the first token arrived; None when none did."""
    output_tokens: float
    """Output tokens the reply carried; 0 for a failed request."""
    failed: bool
    replied: bool = True
    """Succeeded and reported its output tokens: a reply the checks can count."""
    content_end_ns: int | None = None
    """When the last chunk with content arrived. None for a failed request."""
    prompt_tokens: float | None = None
    """Prompt tokens the server reported."""
    max_tokens: int | None = None
    """The output cap sent with the request."""
    finish_reason: str | None = None
    recorded_input: int | None = None
    """Prompt tokens of the recorded request this one replays."""
    recorded_output: int | None = None
    """Output tokens of the recorded reply."""
    request_id: str | None = None
    """The request's own id, which no two rows share."""
    conversation_id: str | None = None
    """The conversation the request belongs to, as the dataset numbers it."""

    @classmethod
    def from_export(cls, row: dict[str, Any]) -> RequestRow | None:
        """Read one line of profile_export.jsonl; None for a request outside the profiling phase."""
        metadata, metrics = row["metadata"], row.get("metrics") or {}
        if metadata.get("benchmark_phase") != "profiling":
            return None
        failed = row.get("error") is not None
        start_ns = metadata["request_start_ns"]
        # The user waits until the server closes the reply, which can be after its last data.
        end_ns = max(
            metadata["request_end_ns"], metadata.get("response_body_eof_ns") or 0
        )
        if failed:
            # request_end_ns is a failed request's last response; files written before request_failed_ns lack it.
            end_ns = metadata.get("request_failed_ns") or end_ns
        reply_end = metadata.get("reply_end") or {}
        recorded = metadata.get("recorded_tokens") or {}

        def value(tag: str) -> float | None:
            # The writer turns a value that is not a number into null: read it as a metric that is not there.
            metric = metrics.get(tag)
            return None if metric is None else metric["value"]

        def at_ns(tag: str) -> int | None:
            if value(tag) is None:
                return None
            metric = metrics[tag]
            return start_ns + round(metric["value"] * _NANOS_PER_UNIT[metric["unit"]])

        output = None if failed else value("output_sequence_length")
        return cls(
            lane=metadata.get("slice_lane")
            if metadata.get("lane") is None
            else metadata["lane"],
            measured=not metadata.get("outside_slice", False),
            start_ns=start_ns,
            end_ns=max(end_ns, start_ns),
            # A failed request's row holds no metrics: its first token, if it had one, is in its metadata.
            first_token_ns=metadata.get("first_token_ns")
            if failed
            else at_ns("time_to_first_token"),
            output_tokens=float(output) if output else 0.0,
            failed=failed,
            replied=output is not None,
            content_end_ns=None if failed else at_ns("request_latency"),
            prompt_tokens=value("usage_prompt_tokens"),
            max_tokens=reply_end.get("max_tokens"),
            finish_reason=reply_end.get("finish_reason"),
            recorded_input=recorded.get("input"),
            recorded_output=recorded.get("output"),
            request_id=metadata.get("x_request_id"),
            conversation_id=metadata.get("conversation_id"),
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


def pooled_speed(rows: Iterable[RequestRow], loop_run: LoopRun | None) -> PooledSpeed:
    """Pooled speed over the measuring window, on all traffic, with each lane's share.

    Every request in flight in the window counts, for the part of it inside: its waiting there, and its output tokens
    there, spread as ``window_throughput`` spreads them. When a lane has several requests in flight at once, each
    one's waiting counts. No requests count when measuring never started.
    """
    window = loop_run.window if loop_run else None
    total = _Tally()
    by_lane: dict[int, _Tally] = defaultdict(_Tally)
    for row in rows if window else ():
        waiting_ns = min(row.end_ns, window.end_ns) - max(row.start_ns, window.start_ns)
        if waiting_ns <= 0:
            continue
        tokens = tokens_inside(row, window.start_ns, window.end_ns)
        total.add(tokens, waiting_ns)
        if row.lane is not None:
            by_lane[row.lane].add(tokens, waiting_ns)
    return PooledSpeed(
        slice_requests=total.count(),
        agents=[
            AgentSpeed(lane=lane, slice_requests=by_lane[lane].count())
            for lane in sorted(by_lane)
        ],
    )


def window_throughput(
    rows: Iterable[RequestRow], loop_run: LoopRun | None
) -> WindowThroughput | None:
    """The server's rate over the measuring window, on all traffic. None when measuring never started.

    A request's input tokens count when its first token arrives, not when it is sent: a request still queued has
    had no prefill. They are the recorded request's count, which a server's own usage figures cannot shade.
    Output tokens are spread evenly from the first token to the end of the reply.

    The time is the window's length plus the idle time the run skipped inside it, so that skipping a pause between
    requests does not raise the rate.
    """
    window = loop_run.window if loop_run else None
    if window is None:
        return None
    input_tokens = output_tokens = 0.0
    requests = without_recorded_input = 0
    for row in rows:
        output = tokens_inside(row, window.start_ns, window.end_ns)
        # A reply with no token count is a failed request to the checks, and earns no tokens here either.
        prefilled = (
            row.replied
            and row.first_token_ns is not None
            and window.start_ns <= row.first_token_ns <= window.end_ns
        )
        if prefilled:
            if row.recorded_input:
                input_tokens += row.recorded_input
            else:
                input_tokens += row.prompt_tokens or 0.0
                without_recorded_input += 1
        output_tokens += output
        requests += prefilled or output > 0
    window_s = (window.end_ns - window.start_ns) / NANOS_PER_SECOND
    idle_skipped_s = sum(
        seconds
        for at_ns, seconds in loop_run.idle_skips
        # A skip made in the instant measuring ends is after it.
        if window.start_ns <= at_ns < window.end_ns
    )
    seconds = window_s + idle_skipped_s
    return WindowThroughput(
        tokens_per_second=(input_tokens + output_tokens) / seconds if seconds else None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        window_s=window_s,
        idle_skipped_s=idle_skipped_s,
        requests=requests,
        requests_without_recorded_input=without_recorded_input,
    )
