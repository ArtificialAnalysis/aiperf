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

import numpy as np
import orjson

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import (
    AgentSpeed,
    FirstTokenWaits,
    PooledSpeed,
    ServerSilence,
    SpeedCount,
    WindowThroughput,
)
from aiperf.common.models.run_check_models import CheckLevels

_NANOS_PER_UNIT = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": NANOS_PER_SECOND, "sec": NANOS_PER_SECOND}  # fmt: skip

QUIET_GAP_FLOOR_NS = NANOS_PER_SECOND
"""A gap between two chunks of one reply is kept from this length up: a reply has too many chunks to keep each."""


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
    replied: bool = True
    """Succeeded and reported its output tokens: a reply the checks can count."""
    content_end_ns: int | None = None
    """When the last chunk with content arrived. None for a failed request in a file that does not give it."""
    prompt_tokens: float | None = None
    """Prompt tokens the server reported."""
    reasoning_tokens: float | None = None
    """Reasoning tokens the server reported; None when it reported none."""
    max_tokens: int | None = None
    """The output cap sent with the request."""
    finish_reason: str | None = None
    recorded_input: int | None = None
    """Prompt tokens of the recorded request this one replays."""
    recorded_output: int | None = None
    """Output tokens of the recorded reply."""
    compression_pct: float | None = None
    """Share of a capped reply's text that zlib removes."""
    context_overflow: bool = False
    request_id: str | None = None
    """The request's own id, which no two rows share."""
    quiet_spans: tuple[tuple[int, int], ...] = ()
    """When nothing of the request arrived: up to its first chunk, after its last, and each long gap between."""
    answered: bool = False
    """A failed request the server refused with an HTTP 4xx status: an answer, where a 5xx or a broken connection
    is none."""
    conversation_id: str | None = None
    turn_index: int | None = None
    """The conversation the request belongs to and its turn in it, as the dataset numbers them."""
    cached_tokens: float | None = None
    """Prompt tokens the server says it read from its cache; None when it does not say."""

    @classmethod
    def from_export(cls, row: dict[str, Any]) -> RequestRow | None:
        """Read one line of profile_export.jsonl; None for a request outside the profiling phase."""
        metadata, metrics = row["metadata"], row.get("metrics") or {}
        if metadata.get("benchmark_phase") != "profiling":
            return None
        failed = row.get("error") is not None
        start_ns = metadata["request_start_ns"]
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
            end_ns=max(metadata["request_end_ns"], start_ns),
            # A failed request's row holds no metrics: its first token, if it had one, is in its metadata.
            first_token_ns=metadata.get("first_token_ns")
            if failed
            else at_ns("time_to_first_token"),
            output_tokens=float(output) if output else 0.0,
            failed=failed,
            replied=output is not None,
            content_end_ns=metadata.get("last_content_ns")
            if failed
            else at_ns("request_latency"),
            prompt_tokens=value("usage_prompt_tokens"),
            reasoning_tokens=value("usage_reasoning_tokens"),
            max_tokens=reply_end.get("max_tokens"),
            finish_reason=reply_end.get("finish_reason"),
            recorded_input=recorded.get("input"),
            recorded_output=recorded.get("output"),
            compression_pct=value("capped_reply_compression"),
            context_overflow=bool(metadata.get("context_overflow_skip")),
            request_id=metadata.get("x_request_id"),
            conversation_id=metadata.get("conversation_id"),
            turn_index=metadata.get("turn_index"),
            cached_tokens=None if failed else value("usage_prompt_cache_read_tokens"),
            quiet_spans=_quiet_spans_of_a_failure(
                start_ns,
                max(metadata["request_end_ns"], start_ns),
                metadata.get("first_token_ns"),
                metadata.get("last_content_ns"),
            )
            if failed
            else _quiet_spans(
                start_ns,
                max(metadata["request_end_ns"], start_ns),
                at_ns("request_latency"),
                metrics.get("inter_chunk_latency"),
            ),
            answered=failed and _is_refusal(row["error"]),
        )


_CLIENT_MADE_ERRORS = frozenset({
    "CreditProcessingError", "CreditReturnBacklogDropped", "RequestCancellationError", "RequestSendTimeout",
    "TimeoutError", "VideoDownloadError", "VideoGenerationError",
})  # fmt: skip
"""Failures the client reports itself, some with a code that looks like an HTTP status: the server sent none."""


def _is_refusal(error: Any) -> bool:
    """Whether a failed request was refused: answered with an HTTP 4xx status, as a prompt too long for the context
    is. A 5xx is no answer: a router gives 500 or 503 for a server behind it that has stopped. 499 is the client's
    own, for a cancel.
    """
    if not isinstance(error, dict) or error.get("type") in _CLIENT_MADE_ERRORS:
        return False
    code = error.get("code")
    return isinstance(code, int) and 400 <= code <= 498


def _quiet_spans_of_a_failure(
    start_ns: int, end_ns: int, first_chunk_ns: int | None, last_chunk_ns: int | None
) -> tuple[tuple[int, int], ...]:
    """When nothing of a failed request arrived: before its first chunk, and after its last where the file has it.

    The file holds no other chunk of a failed request. Between its first and its last it is taken to be arriving.
    """
    if first_chunk_ns is None:
        return ((start_ns, end_ns),) if end_ns > start_ns else ()
    first_chunk_ns = min(max(first_chunk_ns, start_ns), end_ns)
    spans = [(start_ns, first_chunk_ns)]
    if last_chunk_ns is not None:
        spans.append((min(max(last_chunk_ns, first_chunk_ns), end_ns), end_ns))
    return tuple(span for span in spans if span[1] > span[0])


def _quiet_spans(
    start_ns: int, end_ns: int, last_chunk_ns: int | None, gaps: dict[str, Any] | None
) -> tuple[tuple[int, int], ...]:
    """When nothing of a request arrived, from the gaps between its chunks. Every span is inside the request.

    The file gives the time of the last chunk, so the gaps are counted back from it: gaps that add up to more than
    the reply took then run out at its start, and move no chunk past its end.
    """
    if last_chunk_ns is None:
        return ((start_ns, end_ns),) if end_ns > start_ns else ()
    values = (gaps or {}).get("value") or []
    per = _NANOS_PER_UNIT[gaps["unit"]] if values else 1
    last_chunk_ns = min(max(last_chunk_ns, start_ns), end_ns)
    spans = [(last_chunk_ns, end_ns)]
    # Time before the last chunk, as a float: small enough to keep every nanosecond, as a wall-clock time is not.
    back_ns = 0.0
    if values and max(values) * per >= QUIET_GAP_FLOOR_NS:
        for gap in reversed(values):
            if gap * per >= QUIET_GAP_FLOOR_NS:
                spans.append((last_chunk_ns - round(back_ns + gap * per), last_chunk_ns - round(back_ns)))  # fmt: skip
            back_ns += gap * per
    else:
        back_ns = sum(values) * per
    spans.append((start_ns, last_chunk_ns - round(back_ns)))
    inside = ((max(from_ns, start_ns), to_ns) for from_ns, to_ns in spans)
    return tuple(sorted(span for span in inside if span[1] > span[0]))


def read_request_rows(
    path: Path, arrivals: OutputArrivals | None = None
) -> Iterator[RequestRow]:
    """Every profiling request in a profile_export.jsonl file.

    ``arrivals``, when given, is told when each reply's output arrived: a row keeps too little to say it later.
    """
    with path.open("rb") as file:
        for line in file:
            if not line.strip():
                continue
            exported = orjson.loads(line)
            row = RequestRow.from_export(exported)
            if row is None:
                continue
            if arrivals is not None:
                arrivals.add(row, (exported.get("metrics") or {}).get("inter_chunk_latency"))  # fmt: skip
            yield row


class OutputArrivals:
    """Output tokens by the second in which they arrived, over the replies of a per-request file.

    A reply's tokens are shared equally over its chunks, whose times the file gives. Spread evenly from its first
    token to its end instead, a long reply puts tokens into a stall it ran through, and hides the stall.
    """

    def __init__(self) -> None:
        self._by_second: dict[int, float] = defaultdict(float)
        self._seconds = self._tokens = self._before = None

    def add(self, reply: RequestRow, gaps: dict[str, Any] | None) -> None:
        """Count a reply's output where its chunks arrived. ``gaps`` is its inter_chunk_latency metric."""
        if not reply.replied or reply.first_token_ns is None or not reply.output_tokens:
            return
        last_ns = reply.end_ns if reply.content_end_ns is None else reply.content_end_ns
        last_ns = min(max(last_ns, reply.start_ns), reply.end_ns)
        values = (gaps or {}).get("value") or []
        self._seconds = None
        if not values:
            self._by_second[last_ns // NANOS_PER_SECOND] += reply.output_tokens
            return
        # Each chunk's time, counted back from the last chunk, whose time the file gives.
        back = np.cumsum(np.asarray(values, dtype=np.float64)[::-1])[::-1] * _NANOS_PER_UNIT[gaps["unit"]]  # fmt: skip
        times = last_ns - np.rint(np.append(back, 0.0)).astype(np.int64)
        seconds, chunks = np.unique(
            np.maximum(times, reply.start_ns) // NANOS_PER_SECOND, return_counts=True
        )
        share = reply.output_tokens / (len(values) + 1)
        for second, count in zip(seconds.tolist(), chunks.tolist(), strict=True):
            self._by_second[second] += share * count

    def rate_over(self, spans: list[tuple[int, int]]) -> float:
        """Output tokens per nanosecond over the spans together."""
        tokens = sum(self._until(to_ns) - self._until(from_ns) for from_ns, to_ns in spans)  # fmt: skip
        return tokens / sum(to_ns - from_ns for from_ns, to_ns in spans)

    def _until(self, at_ns: int) -> float:
        """Output that arrived before ``at_ns``; within a second it is taken to arrive evenly."""
        if self._seconds is None:
            self._seconds = np.array(sorted(self._by_second), dtype=np.int64)
            self._tokens = np.array([self._by_second[s] for s in self._seconds.tolist()])  # fmt: skip
            self._before = np.concatenate(([0.0], np.cumsum(self._tokens)))
        second, part_ns = divmod(at_ns, NANOS_PER_SECOND)
        at = int(np.searchsorted(self._seconds, second))
        total = float(self._before[at])
        if at < len(self._seconds) and self._seconds[at] == second:
            total += float(self._tokens[at]) * part_ns / NANOS_PER_SECOND
        return total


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


def waiting_inside(row: RequestRow, window: MeasuringWindow) -> int | None:
    """Nanoseconds of a request's waiting that fall inside the measuring window; None for a request not in flight
    inside it. This is what "all traffic" counts.

    A request that only touches the window's edge is not in flight inside it, unless it lies wholly at that instant.
    """
    waiting_ns = min(row.end_ns, window.end_ns) - max(row.start_ns, window.start_ns)
    if waiting_ns < 0 or (waiting_ns == 0 and row.end_ns > row.start_ns):
        return None
    return waiting_ns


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
        waiting_ns = waiting_inside(row, window)
        if waiting_ns is None:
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


def window_throughput(
    rows: Iterable[RequestRow], loop_run: LoopRun | None
) -> WindowThroughput | None:
    """The server's rate over the measuring window, on all traffic. None when measuring never started.

    A request's input tokens count when its first token arrives, not when it is sent: a request still queued has
    had no prefill. They are the recorded request's count, which a server's own usage figures cannot shade.
    Output tokens are spread as for pooled speed.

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
        if window.start_ns <= at_ns <= window.end_ns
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


def server_silence(
    rows: Iterable[RequestRow], loop_run: LoopRun | None
) -> ServerSilence | None:
    """The longest time inside the measuring window with a request in flight and nothing arriving on any request.

    None when measuring never started. Sending a request does not end a silence, and neither does a request that
    fails with no answer, as on a timeout, a broken connection or a 5xx status: the server sent nothing. A refusal
    with an HTTP 4xx status is an answer, and ends one. A failed reply is taken to be arriving from its first chunk to its last,
    the two the file keeps of it. A silence still going when measuring stops ends there.
    """
    window = loop_run.window if loop_run else None
    if window is None:
        return None
    events = _silence_events(rows, window)
    longest_ns, from_ns, most_then = 0, None, None
    in_flight = quiet = most = 0
    began_ns: int | None = None
    for at_ns in sorted(events):
        flight_change, quiet_change, arrived = events[at_ns]
        in_flight += flight_change
        quiet += quiet_change
        silent = in_flight > 0 and quiet == in_flight
        if began_ns is not None and (arrived or not silent):
            lasted_ns = min(at_ns, window.end_ns) - max(began_ns, window.start_ns)
            if lasted_ns > longest_ns:
                longest_ns, from_ns, most_then = lasted_ns, max(began_ns, window.start_ns), most  # fmt: skip
            began_ns = None
        if at_ns >= window.end_ns:
            break
        if silent:
            # The most in flight at one moment of a silence: requests sent into it count, ones that left it too.
            most = in_flight if began_ns is None else max(most, in_flight)
            began_ns = at_ns if began_ns is None else began_ns
    return ServerSilence(
        longest_s=longest_ns / NANOS_PER_SECOND,
        longest_from_s=None
        if from_ns is None
        else (from_ns - window.start_ns) / NANOS_PER_SECOND,
        requests_in_flight=most_then,
    )


def _silence_events(
    rows: Iterable[RequestRow], window: MeasuringWindow
) -> dict[int, list[int]]:
    """By time: the change in requests in flight, the change in those with nothing arriving, and whether
    something arrived then."""
    events: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        last_ns, arrives = _flight(row)
        if row.answered:
            # The answer came at the request's end, whenever the request left flight.
            events[row.end_ns][2] |= 1
        if last_ns <= window.start_ns or row.start_ns >= window.end_ns:
            continue
        events[row.start_ns][0] += 1
        events[last_ns][0] -= 1
        events[last_ns][2] |= arrives
        if row.failed and row.first_token_ns is not None:
            # Its first chunk arrived, also when it came as the request was sent or as it failed.
            events[min(max(row.first_token_ns, row.start_ns), last_ns)][2] |= 1
        for from_ns, to_ns in row.quiet_spans:
            # A span is counted only while its request is in flight, whatever the row says.
            from_ns, to_ns = max(from_ns, row.start_ns), min(to_ns, last_ns)
            if to_ns > from_ns:
                events[from_ns][1] += 1
                events[to_ns][1] -= 1
                # A span that ends before its request does ends with a chunk.
                events[to_ns][2] |= int(to_ns < last_ns) | arrives
    # Measuring stopping ends a silence, so that what is counted in flight is what was in flight then.
    events[window.end_ns][2] |= 1
    return events


def _flight(row: RequestRow) -> tuple[int, int]:
    """Until when a request counts as in flight, and whether something arrived from the server then."""
    if not row.failed:
        return row.end_ns, 1
    if row.first_token_ns is None or row.content_end_ns is not None:
        return row.end_ns, int(row.answered)
    # A file from before a failed reply's last chunk was kept: what came after its first is not known.
    return max(row.first_token_ns, row.start_ns), 1


WAIT_LEVELS = CheckLevels(invalid_above=600)
"""The wait limit, in seconds: over 10 minutes the run is invalid."""
LONG_WAIT_SECONDS = 300
"""A wait worth counting in the results. It is no flag: the longest wait is published beside every point."""


def first_token_waits(
    rows: list[RequestRow],
    window: MeasuringWindow | None,
    levels: CheckLevels = WAIT_LEVELS,
    *,
    every_row_names_its_lane: bool = False,
) -> FirstTokenWaits | None:
    """Each request's wait for a first token, by the lane that sent it.

    A lane's requests up to its first reply are left out of the limit: they carry its whole history, and go out
    with every other lane's. That is its first request, and any sent again because the one before failed. A first
    request the server refused as too long counts as the lane's first reply here too.

    A request that ended with no first token is still a wait. It lasts until the lane's next first token after
    the request ended, or until sending stopped: replies that other lanes still had in flight do not lengthen it.
    Only the time the lane had a request waiting for a first token counts. The recorded pause between a lane's
    requests is not the server's: counted, a request that failed at once before a long pause read as a long wait.

    None when a row names no lane, as in an export from before every row did: its lanes' first requests cannot
    be told apart. With ``every_row_names_its_lane``, the client that wrote the file names the lane on every row,
    so a row with none is a fault in the records: it is left out here, and the rest are still graded.
    """
    if every_row_names_its_lane:
        rows = [row for row in rows if row.lane is not None]
    elif any(row.lane is None for row in rows):
        return None
    sending_stopped_ns = (
        window.end_ns if window else max((row.end_ns for row in rows), default=0)
    )
    by_lane: dict[int, list[RequestRow]] = defaultdict(list)
    for row in rows:
        by_lane[row.lane].append(row)
    first_waits_ns: list[int] = []
    later_waits: list[tuple[int, RequestRow]] = []
    waited_until: dict[int, int] = {}
    for lane_rows in by_lane.values():
        lane_rows.sort(key=lambda row: (row.start_ns, row.end_ns))
        first_tokens_ns = sorted(
            row.first_token_ns for row in lane_rows if row.first_token_ns is not None
        )
        waiting = _WaitingTime(lane_rows)
        had_first_reply = False
        for row in lane_rows:
            if row.first_token_ns is not None:
                wait_ns = max(0, row.first_token_ns - row.start_ns)
            else:
                # Not one that a request sent alongside it got while this one was still waiting.
                later = bisect.bisect_left(first_tokens_ns, row.end_ns)
                waited_until_ns = (
                    first_tokens_ns[later]
                    if later < len(first_tokens_ns)
                    else max(row.end_ns, sending_stopped_ns)
                )
                wait_ns = waiting.between(row.start_ns, waited_until_ns)
                waited_until[id(row)] = waited_until_ns
            if had_first_reply:
                later_waits.append((wait_ns, row))
            else:
                first_waits_ns.append(wait_ns)
            # A request refused as too long for the server's context is an answer: the lane's first, if none came
            # before, as it is where measuring starts.
            had_first_reply = (
                had_first_reply
                or (row.first_token_ns is not None and not row.failed)
                or row.context_overflow
            )
    later_waits_ns = [wait_ns for wait_ns, _ in later_waits]
    every_wait_ns = first_waits_ns + later_waits_ns
    reply = _reply_after_longest_wait(later_waits)
    return FirstTokenWaits(
        longest_s=max(every_wait_ns) / NANOS_PER_SECOND if every_wait_ns else None,
        longest_after_first_s=max(later_waits_ns) / NANOS_PER_SECOND
        if later_waits_ns
        else None,
        longest_after_first_reply_tokens=reply.output_tokens if reply else None,
        longest_after_first_reply_s=max(0, reply.end_ns - reply.first_token_ns)
        / NANOS_PER_SECOND
        if reply
        else None,
        longest_after_first_requests_without_first_token=_requests_behind_longest_wait(
            later_waits, by_lane, waited_until
        ),
        over_5_minutes=_waits_over(later_waits_ns, LONG_WAIT_SECONDS),
        over_invalid=_waits_over(later_waits_ns, levels.invalid_above),
        over_5_minutes_sent_before_measuring=_waits_over(
            [wait_ns for wait_ns, row in later_waits if row.start_ns < window.start_ns],
            LONG_WAIT_SECONDS,
        )
        if window
        else None,
    )


class _WaitingTime:
    """The time a lane had at least one request waiting for a first token, for any span of the run."""

    def __init__(self, lane_rows: list[RequestRow]) -> None:
        """``lane_rows`` are one lane's requests, in order of start. A request waits from its start to its first
        token, or to its end when it got none."""
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._before: list[int] = []
        waited_ns = 0
        for row in lane_rows:
            end_ns = row.end_ns if row.first_token_ns is None else row.first_token_ns
            if self._ends and row.start_ns <= self._ends[-1]:
                waited_ns += max(0, end_ns - self._ends[-1])
                self._ends[-1] = max(self._ends[-1], end_ns)
                continue
            self._starts.append(row.start_ns)
            self._ends.append(max(end_ns, row.start_ns))
            self._before.append(waited_ns)
            waited_ns += self._ends[-1] - row.start_ns

    def _until(self, at_ns: int) -> int:
        span = bisect.bisect_right(self._starts, at_ns) - 1
        if span < 0:
            return 0
        return self._before[span] + min(at_ns, self._ends[span]) - self._starts[span]

    def between(self, from_ns: int, to_ns: int) -> int:
        """Nanoseconds of waiting from ``from_ns`` to ``to_ns``."""
        return max(0, self._until(to_ns) - self._until(from_ns))


def _reply_after_longest_wait(waits: list[tuple[int, RequestRow]]) -> RequestRow | None:  # fmt: skip
    """The reply that ended the longest of the waits after a lane's first reply, each given with its request.

    None when that request got no first token of its own, or did not succeed with a token count.
    """
    if not waits:
        return None
    _, row = max(waits, key=lambda wait: wait[0])
    return row if row.replied and row.first_token_ns is not None else None


def _requests_behind_longest_wait(
    waits: list[tuple[int, RequestRow]],
    by_lane: dict[int, list[RequestRow]],
    waited_until: dict[int, int],
) -> int | None:
    """How many requests the longest wait after a lane's first reply runs over, when it is not one request's.

    A request that got no first token waits until its lane's next one. The wait then takes in every later request
    of the lane that got none either: this counts them, the first included. None when the request that waited
    longest got its own first token.
    """
    if not waits:
        return None
    _, row = max(waits, key=lambda wait: wait[0])
    if row.first_token_ns is not None:
        return None
    until_ns = waited_until[id(row)]
    behind = sum(
        other.first_token_ns is None and row.start_ns <= other.start_ns < until_ns
        for other in by_lane[row.lane]
    )
    return max(1, behind)


def _waits_over(waits_ns: list[int], level_s: float | None) -> int:
    """How many waits are longer than a level in seconds; none when the level does not apply."""
    if level_s is None:
        return 0
    return sum(wait_ns > level_s * NANOS_PER_SECOND for wait_ns in waits_ns)
