# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import approx, param

from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.metrics.loop_scoring import (
    OutputArrivals,
    RequestRow,
    first_token_waits,
    pooled_speed,
    read_request_rows,
    server_silence,
    tokens_inside,
    window_throughput,
)

S = 1_000_000_000
MS = 1_000_000


def row(
    start_s: float,
    end_s: float,
    *,
    tokens: float = 0.0,
    first_token_s: float | None = None,
    lane: int | None = 0,
    measured: bool = True,
    failed: bool = False,
) -> RequestRow:
    """A request; by default its first token arrives as it is sent, and a failed one has none."""
    first = start_s if first_token_s is None and not failed else first_token_s
    return RequestRow(
        lane=lane,
        measured=measured,
        start_ns=round(start_s * S),
        end_ns=round(end_s * S),
        first_token_ns=None if first is None else round(first * S),
        output_tokens=0.0 if failed else tokens,
        failed=failed,
    )


def window(start_s: float, end_s: float) -> MeasuringWindow:
    return MeasuringWindow(
        start_ns=round(start_s * S), end_ns=round(end_s * S), ended_by="time"
    )


def export_row(**overrides: Any) -> dict[str, Any]:
    """One line of profile_export.jsonl for a reply of 100 tokens in 2 s, first token after 500 ms."""
    exported: dict[str, Any] = {
        "metadata": {
            "benchmark_phase": "profiling",
            "lane": 3,
            "slice_lane": 3,
            "outside_slice": False,
            "request_start_ns": 10 * S,
            "request_end_ns": 12 * S,
        },
        "metrics": {
            "time_to_first_token": {"value": 500.0, "unit": "ms"},
            "output_sequence_length": {"value": 100, "unit": "tokens"},
        },
    }
    for key, value in overrides.items():
        if key in ("metrics", "error"):
            exported[key] = value
        else:
            exported["metadata"][key] = value
    return exported


def test_from_export_reads_times_tokens_and_lane() -> None:
    assert RequestRow.from_export(export_row()) == RequestRow(
        lane=3,
        measured=True,
        start_ns=10 * S,
        end_ns=12 * S,
        first_token_ns=10 * S + S // 2,
        output_tokens=100.0,
        failed=False,
        # A row that gives no time for its chunks had nothing arrive until its end.
        quiet_spans=((10 * S, 12 * S),),
    )


def test_from_export_reads_when_nothing_of_the_reply_arrived() -> None:
    # The first chunk comes 500 ms in, the last 1,900 ms in, and the reply ends at 2 s. One gap is over a second.
    metrics = {
        "time_to_first_token": {"value": 500.0, "unit": "ms"},
        "output_sequence_length": {"value": 100, "unit": "tokens"},
        "request_latency": {"value": 1900.0, "unit": "ms"},
        "inter_chunk_latency": {"value": [100.0, 1200.0, 100.0], "unit": "ms"},
    }

    request = RequestRow.from_export(export_row(metrics=metrics))

    assert request.quiet_spans == (
        (10 * S, 10 * S + 500 * MS),
        (10 * S + 600 * MS, 10 * S + 1800 * MS),
        (10 * S + 1900 * MS, 12 * S),
    )


def test_from_export_gaps_longer_than_the_reply_took_stay_inside_the_request() -> None:
    # The last chunk comes 2 s in, and the gaps before it add up to 2.4 s: they are counted back from it.
    metrics = {
        "output_sequence_length": {"value": 100, "unit": "tokens"},
        "request_latency": {"value": 2000.0, "unit": "ms"},
        "inter_chunk_latency": {"value": [1200.0, 1200.0], "unit": "ms"},
    }

    request = RequestRow.from_export(export_row(metrics=metrics))

    assert request.quiet_spans == (
        (10 * S, 10 * S + 800 * MS),
        (10 * S + 800 * MS, 12 * S),
    )


def test_from_export_many_gaps_keep_a_long_one_at_its_own_time() -> None:
    # 50,000 gaps of a third of a millisecond, then one of 2 s, at a wall-clock time a float cannot hold exactly.
    start_ns = 1_800_000_000_000_000_123
    gaps = [1 / 3] * 50_000 + [2000.0]
    took_ms = 100.0 + sum(gaps)
    metrics = {
        "output_sequence_length": {"value": 100, "unit": "tokens"},
        "request_latency": {"value": took_ms, "unit": "ms"},
        "inter_chunk_latency": {"value": gaps, "unit": "ms"},
    }
    exported = export_row(
        metrics=metrics,
        request_start_ns=start_ns,
        request_end_ns=start_ns + round(took_ms * MS),
    )

    request = RequestRow.from_export(exported)

    last_chunk_ns = start_ns + round(took_ms * MS)
    assert request.quiet_spans[-1] == (last_chunk_ns - 2000 * MS, last_chunk_ns)
    assert request.quiet_spans[0] == (start_ns, approx(start_ns + 100 * MS, abs=1000))


def test_from_export_reply_of_one_chunk_is_quiet_before_it_and_after() -> None:
    metrics = {
        "output_sequence_length": {"value": 100, "unit": "tokens"},
        "request_latency": {"value": 1500.0, "unit": "ms"},
    }

    request = RequestRow.from_export(export_row(metrics=metrics))

    assert request.quiet_spans == (
        (10 * S, 10 * S + 1500 * MS),
        (10 * S + 1500 * MS, 12 * S),
    )


def test_from_export_failed_request_is_quiet_up_to_its_first_token_or_its_end() -> None:
    error = {"code": 500, "type": "InternalServerError", "message": "boom"}

    none = RequestRow.from_export(export_row(error=error, metrics={}))
    one = RequestRow.from_export(
        export_row(error=error, metrics={}, first_token_ns=11 * S)
    )

    assert none.quiet_spans == ((10 * S, 12 * S),)
    assert one.quiet_spans == ((10 * S, 11 * S),)


@pytest.mark.parametrize(
    ("error", "answered"),
    [
        param({"code": 400, "type": "Bad Request", "message": "too long"}, True, id="refused"),
        param({"code": 422, "type": "Unprocessable Entity", "message": ""}, True, id="another-refusal"),
        param({"code": 503, "type": "Service Unavailable", "message": "No available workers"}, False, id="a-routers-word-for-a-stopped-server"),
        param({"code": 500, "type": "Internal Server Error", "message": "error sending request"}, False, id="server-error"),
        param({"code": None, "type": "ClientConnectorError", "message": ""}, False, id="no-connection"),
        param({"code": None, "type": "TimeoutError", "message": ""}, False, id="timeout"),
        param({"code": 499, "type": "RequestCancellationError", "message": ""}, False, id="cancelled-by-the-client"),
        param({"code": 0, "type": "RequestSendTimeout", "message": ""}, False, id="no-status"),
        param({"code": 400, "type": "SSEResponseError", "message": ""}, True, id="refusal-in-the-stream"),
        param({"code": 500, "type": "SSEResponseError", "message": ""}, False, id="server-error-in-the-stream"),
        param({"code": 500, "type": "CreditProcessingError", "message": ""}, False, id="failed-in-the-client-before-sending"),
        param({"code": 504, "type": "TimeoutError", "message": ""}, False, id="the-clients-own-timeout"),
    ],
)  # fmt: skip
def test_from_export_failed_request_is_answered_when_the_server_refused_it(
    error: dict[str, Any], answered: bool
) -> None:
    failed = RequestRow.from_export(export_row(error=error, metrics={}))

    assert failed.answered is answered


def test_from_export_reply_that_succeeded_is_not_a_failure_that_was_answered() -> None:
    assert RequestRow.from_export(export_row()).answered is False


def test_from_export_failed_reply_is_quiet_before_its_first_chunk_and_after_its_last() -> (
    None
):
    error = {"code": None, "type": "TimeoutError", "message": "timed out"}

    failed = RequestRow.from_export(
        export_row(
            error=error,
            metrics={},
            first_token_ns=11 * S,
            last_content_ns=11 * S + 500 * MS,
        )
    )

    assert failed.quiet_spans == ((10 * S, 11 * S), (11 * S + 500 * MS, 12 * S))
    assert failed.content_end_ns == 11 * S + 500 * MS


def test_from_export_failed_request_with_a_first_token_before_it_was_sent_is_never_quiet() -> (
    None
):
    error = {"code": 500, "type": "InternalServerError", "message": "boom"}

    failed = RequestRow.from_export(
        export_row(error=error, metrics={}, first_token_ns=9 * S)
    )

    assert failed.quiet_spans == ()


def test_from_export_reads_what_the_checks_grade() -> None:
    exported = export_row(
        reply_end={"max_tokens": 64, "finish_reason": "length"},
        recorded_tokens={"input": 60, "output": 20},
        context_overflow_skip=False,
    )
    exported["metrics"] |= {
        "request_latency": {"value": 1500.0, "unit": "ms"},
        "usage_prompt_tokens": {"value": 61, "unit": "tokens"},
        "capped_reply_compression": {"value": 12.5, "unit": "%"},
    }

    read = RequestRow.from_export(exported)

    assert (read.max_tokens, read.finish_reason) == (64, "length")
    assert (read.recorded_input, read.recorded_output) == (60, 20)
    assert read.content_end_ns == round(11.5 * S)
    assert (read.prompt_tokens, read.compression_pct) == (61, 12.5)
    assert read.replied and not read.context_overflow


def test_from_export_row_from_before_these_fields_were_recorded_has_none() -> None:
    read = RequestRow.from_export(export_row())

    assert (read.max_tokens, read.recorded_output, read.prompt_tokens) == (None,) * 3


def test_from_export_failed_request_keeps_its_waiting_and_has_no_tokens() -> None:
    failed = RequestRow.from_export(export_row(error={"message": "boom"}, metrics={}))

    assert failed.failed
    assert (failed.end_ns - failed.start_ns, failed.output_tokens) == (2 * S, 0.0)
    assert failed.first_token_ns is None


def test_from_export_failed_request_that_had_a_first_token_keeps_its_time() -> None:
    failed = RequestRow.from_export(
        export_row(error={"message": "boom"}, metrics={}, first_token_ns=10 * S + 1)
    )

    assert (failed.first_token_ns, failed.output_tokens) == (10 * S + 1, 0.0)


def test_from_export_metric_written_with_no_value_reads_as_missing() -> None:
    exported = export_row()
    exported["metrics"]["time_to_first_token"] = {"value": None, "unit": "ms"}
    exported["metrics"]["usage_prompt_tokens"] = {"value": None, "unit": "tokens"}

    read = RequestRow.from_export(exported)

    assert (read.first_token_ns, read.prompt_tokens) == (None, None)
    assert read.output_tokens == 100


def test_from_export_keeps_the_requests_own_id() -> None:
    assert RequestRow.from_export(export_row(x_request_id="r-1")).request_id == "r-1"


def test_from_export_request_sent_for_load_is_not_measured() -> None:
    assert not RequestRow.from_export(export_row(outside_slice=True)).measured


def test_from_export_request_outside_profiling_is_left_out() -> None:
    assert RequestRow.from_export(export_row(benchmark_phase="warmup")) is None


@pytest.mark.parametrize(
    "window_s, expected",
    [
        param((0, 100), 100.0, id="reply-wholly-inside"),
        param((0, 11), 50.0, id="window-ends-halfway-through-the-reply"),
        param((11, 100), 50.0, id="window-starts-halfway-through-the-reply"),
        param((0, 10), 0.0, id="window-ends-as-the-first-token-arrives"),
        param((20, 30), 0.0, id="reply-before-the-window"),
    ],
)  # fmt: skip
def test_tokens_inside_spreads_tokens_evenly_from_first_token_to_end(
    window_s: tuple[float, float], expected: float
) -> None:
    reply = row(8, 12, tokens=100, first_token_s=10)

    assert tokens_inside(reply, window_s[0] * S, window_s[1] * S) == approx(expected)


def test_tokens_inside_reply_with_no_first_token_has_none() -> None:
    assert tokens_inside(row(0, 5, failed=True), 0, 10 * S) == 0.0


def test_pooled_speed_slice_requests_divides_all_tokens_by_all_waiting() -> None:
    rows = [
        row(0, 10, tokens=1000, lane=0),
        row(0, 30, tokens=1000, lane=1),
        row(40, 50, tokens=500, lane=1, measured=False),
    ]

    speed = pooled_speed(rows, window=None)

    # 2,000 tokens over 40 s of waiting; the request sent for load is left out.
    assert speed.slice_requests.tokens_per_second == approx(50.0)
    assert speed.slice_requests.requests == 2
    assert speed.all_traffic is None


def test_pooled_speed_failed_request_adds_waiting_and_no_tokens() -> None:
    rows = [row(0, 10, tokens=1000), row(10, 20, failed=True)]

    speed = pooled_speed(rows, window=None)

    assert speed.slice_requests.tokens_per_second == approx(50.0)


def test_pooled_speed_two_requests_in_flight_at_once_both_count_their_waiting() -> None:
    # A lane with a subagent: 2,000 tokens while two requests each wait 10 s.
    rows = [row(0, 10, tokens=1000), row(0, 10, tokens=1000)]

    speed = pooled_speed(rows, window=None)

    assert speed.slice_requests.waiting_s == approx(20.0)
    assert speed.slice_requests.tokens_per_second == approx(100.0)


def test_pooled_speed_all_traffic_clips_to_the_window_and_counts_load_requests() -> (
    None
):
    rows = [
        row(0, 20, tokens=200, lane=0),  # 10 s and 100 tokens inside
        row(10, 20, tokens=300, lane=1, measured=False),  # wholly inside, sent for load
        row(25, 40, tokens=900, lane=0),  # 5 s and 300 tokens inside
        row(40, 50, tokens=100, lane=1),  # after the window
    ]

    speed = pooled_speed(rows, window(10, 30))

    assert speed.all_traffic.requests == 3
    assert speed.all_traffic.waiting_s == approx(25.0)
    assert speed.all_traffic.output_tokens == approx(700.0)
    assert speed.all_traffic.tokens_per_second == approx(28.0)


def test_pooled_speed_gives_each_lane_its_share_of_both_counts() -> None:
    rows = [
        row(0, 10, tokens=100, lane=0),
        row(0, 10, tokens=300, lane=1),
        row(10, 20, tokens=500, lane=1, measured=False),
    ]

    agents = pooled_speed(rows, window(0, 20)).agents

    assert [agent.lane for agent in agents] == [0, 1]
    assert agents[0].slice_requests.tokens_per_second == approx(10.0)
    assert agents[1].slice_requests.tokens_per_second == approx(30.0)
    assert agents[1].all_traffic.tokens_per_second == approx(40.0)


def test_pooled_speed_no_requests_has_no_speed() -> None:
    speed = pooled_speed([], window(0, 10))

    assert speed.slice_requests.tokens_per_second is None
    assert speed.all_traffic.tokens_per_second is None


def test_first_token_waits_lanes_first_request_is_left_out_of_the_limit() -> None:
    rows = [
        row(0, 500, first_token_s=400, lane=0),
        row(500, 520, first_token_s=510, lane=0),
        row(0, 30, first_token_s=20, lane=1),
        row(30, 100, first_token_s=90, lane=1),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_s == approx(400)
    assert waits.longest_after_first_s == approx(60)
    assert (waits.over_5_minutes, waits.over_invalid) == (0, 0)


def test_first_token_waits_first_request_sent_again_after_failing_is_left_out_too() -> (
    None
):
    rows = [
        row(0, 2, failed=True, lane=0),
        # Sent again with the lane's whole history, in the same crowd of first requests.
        row(3, 700, first_token_s=605, lane=0),
        row(700, 720, first_token_s=705, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(5)
    # The second between the failed request and the one sent in its place is the lane's pause, not a wait.
    assert waits.longest_s == approx(604)


def test_first_token_waits_reply_that_failed_after_its_first_token_waited_until_that_token() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        # Its first token comes after 1 s; it streams for 11 minutes and is then cut off.
        row(20, 680, first_token_s=21, failed=True, lane=0),
        row(680, 700, first_token_s=682, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(2)
    assert (waits.over_5_minutes, waits.over_invalid) == (0, 0)


def test_first_token_waits_token_of_a_reply_that_later_failed_ends_an_earlier_failed_requests_wait() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        # Refused at once; the request sent next gets a first token 2 s later and fails ten minutes on.
        row(100, 101, failed=True, lane=0),
        row(101, 703, first_token_s=103, failed=True, lane=0),
        row(703, 710, first_token_s=705, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    # The refused request waited 3 s for its user's next token, not the ten minutes that reply then ran.
    assert waits.longest_after_first_s == approx(3)


def test_first_token_waits_first_request_that_failed_mid_reply_is_not_the_lanes_first_reply() -> (
    None
):
    rows = [
        row(0, 300, first_token_s=200, failed=True, lane=0),
        # Sent again with the lane's whole history.
        row(301, 1000, first_token_s=905, lane=0),
        row(1000, 1010, first_token_s=1003, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(3)


def test_first_token_waits_request_with_no_first_token_waits_for_the_lanes_next_one() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        row(10, 70, failed=True, lane=0),
        row(70, 400, first_token_s=380, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    # The failed request is sent at 10 s; its lane next gets a first token at 380 s.
    assert waits.longest_after_first_s == approx(370)
    assert (waits.over_5_minutes, waits.over_invalid) == (2, 0)


def test_first_token_waits_give_the_tokens_and_time_of_the_reply_after_the_longest_wait() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        row(10, 30, tokens=400, first_token_s=12, lane=0),
        # Nothing arrives for ten minutes, then 6,547 tokens within a fifth of a second.
        row(30, 635.1, tokens=6547, first_token_s=634.9, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(604.9)
    assert waits.longest_after_first_reply_tokens == approx(6547)
    assert waits.longest_after_first_reply_s == approx(0.2)


def test_first_token_waits_request_that_failed_at_once_does_not_wait_through_the_pause_after_it() -> (
    None
):
    """One refused request before a 15-minute recorded pause is not a 15-minute wait."""
    rows = [
        row(0, 10, lane=0),
        row(10, 10.4, failed=True, lane=0),
        row(910.4, 930, first_token_s=912.4, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    # 0.4 s for the refusal, and 2 s for the next request's first token.
    assert waits.longest_after_first_s == approx(2.4)
    assert (waits.over_5_minutes, waits.over_invalid) == (0, 0)
    assert waits.longest_after_first_requests_without_first_token == 1


def test_first_token_waits_request_dropped_after_a_long_wait_still_counts_with_the_next_ones_wait() -> (
    None
):
    """A server cannot shorten a wait by failing the request: the lane is still without a first token."""
    rows = [
        row(0, 10, lane=0),
        row(10, 550, failed=True, lane=0),
        row(610, 800, first_token_s=790, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    # 540 s on the dropped request and 180 s on the next; the minute between them is the lane's pause.
    assert waits.longest_after_first_s == approx(720)
    assert waits.over_invalid == 1


def test_first_token_waits_run_of_refused_requests_counts_the_time_they_took() -> None:
    refused = [row(20 + i, 20.4 + i, failed=True, lane=0) for i in range(700)]
    rows = [row(0, 10, lane=0), *refused, row(720, 740, first_token_s=722, lane=0)]

    waits = first_token_waits(rows, window=None)

    # 700 refusals of 0.4 s, a second apart, then 2 s: the first of them waited through all of it.
    assert waits.longest_after_first_s == approx(700 * 0.4 + 2)
    # The wait is not one request's, and the figures say how many it runs over.
    assert waits.longest_after_first_requests_without_first_token == 700


def test_first_token_waits_longest_wait_of_a_request_that_got_its_first_token_is_one_requests() -> (
    None
):
    rows = [row(0, 10, lane=0), row(20, 400, first_token_s=350, lane=0)]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(330)
    assert waits.longest_after_first_requests_without_first_token is None


def test_first_token_waits_reply_already_streaming_on_the_lane_is_not_a_wait() -> None:
    rows = [
        row(0, 10, lane=0),
        # A subagent of the lane: its first token came at 6 s, and it streams through the pause.
        row(5, 500, first_token_s=6, lane=0),
        row(10, 10.4, failed=True, lane=0),
        row(600, 620, first_token_s=602, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(2.4)


def test_first_token_waits_lane_whose_first_request_was_refused_for_length_is_in_the_limit() -> (
    None
):
    """Such a refusal is the lane's first reply where measuring starts, so it is here too."""
    refused_first = dataclasses.replace(
        row(0, 0.4, failed=True, lane=0), context_overflow=True
    )
    rows = [refused_first, row(1, 400, first_token_s=350, lane=0)]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(349)
    assert waits.over_5_minutes == 1


@pytest.mark.parametrize(
    "waited_longest",
    [
        param(row(10, 400, failed=True, lane=0), id="request-with-no-first-token"),
        param(
            dataclasses.replace(row(10, 400, first_token_s=380, lane=0), replied=False),
            id="reply-with-no-token-count",
        ),
    ],
)  # fmt: skip
def test_first_token_waits_longest_wait_that_did_not_end_in_a_counted_reply_gives_no_reply(
    waited_longest: RequestRow,
) -> None:
    rows = [
        row(0, 10, lane=0),
        waited_longest,
        row(400, 420, tokens=100, first_token_s=402, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s > 300
    assert waits.longest_after_first_reply_tokens is None
    assert waits.longest_after_first_reply_s is None


def test_first_token_waits_first_token_of_a_request_sent_alongside_does_not_end_the_wait() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        row(100, 130, first_token_s=105, lane=0),
        # Sent alongside it, hangs for 20 minutes and times out.
        row(101, 1301, failed=True, lane=0),
        row(1301, 1320, first_token_s=1310, lane=0),
    ]

    waits = first_token_waits(rows, window=None)

    assert waits.longest_after_first_s == approx(1209)


def test_first_token_waits_failure_just_before_sending_stops_waits_its_own_time() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        row(3595, 3596, failed=True, lane=0),
        row(0, 10, lane=1),
        # Another lane's reply is still in flight 12 minutes after sending stopped.
        row(3590, 4320, lane=1),
    ]

    waits = first_token_waits(rows, window(0, 3600))

    # Its lane has nothing waiting after it, whatever another lane still has in flight.
    assert waits.longest_after_first_s == approx(1)


def test_first_token_waits_request_still_waiting_when_sending_stops_counts_to_its_own_end() -> (
    None
):
    rows = [row(0, 10, lane=0), row(3000, 3900, failed=True, lane=0)]

    waits = first_token_waits(rows, window(0, 3600))

    assert waits.longest_after_first_s == approx(900)


def test_first_token_waits_row_with_no_lane_from_a_client_that_names_every_lane_is_left_out() -> (
    None
):
    rows = [
        row(0, 10, lane=0),
        row(10, 400, first_token_s=350, lane=0),
        row(20, 30, lane=None),
    ]

    waits = first_token_waits(rows, window=None, every_row_names_its_lane=True)

    assert waits.longest_after_first_s == approx(340)


def test_first_token_waits_export_that_names_no_lane_has_none() -> None:
    rows = [row(0, 10, lane=0), row(0, 10, lane=None)]

    assert first_token_waits(rows, window=None) is None


def measured_for(start_s: float, end_s: float, **loop_run: Any) -> LoopRun:
    return LoopRun(lanes=1, window=window(start_s, end_s), **loop_run)


def with_input(request: RequestRow, recorded: int | None, served: float | None = None) -> RequestRow:  # fmt: skip
    """The request with its recorded prompt size and the prompt tokens the server reported."""
    return dataclasses.replace(request, recorded_input=recorded, prompt_tokens=served)


def test_window_throughput_counts_input_and_output_tokens_over_the_window() -> None:
    rows = [with_input(row(10, 20, tokens=100), recorded=900)]

    throughput = window_throughput(rows, measured_for(0, 100))

    assert (throughput.input_tokens, throughput.output_tokens) == (900, 100)
    assert throughput.tokens_per_second == approx(10.0)
    assert throughput.requests == 1


def test_window_throughput_input_counts_when_the_first_token_arrives_not_when_sent() -> (
    None
):
    rows = [
        # Sent before measuring, first token inside it: its prefill counts.
        with_input(row(0, 60, tokens=100, first_token_s=50), recorded=900),
        # Sent while measuring but still queued at its end: no prefill has happened.
        with_input(row(90, 150, tokens=100, first_token_s=140), recorded=5000),
    ]

    throughput = window_throughput(rows, measured_for(40, 100))

    assert throughput.input_tokens == 900
    assert throughput.output_tokens == approx(100)


def test_window_throughput_input_is_the_recorded_count_not_the_servers() -> None:
    rows = [with_input(row(10, 20, tokens=100), recorded=900, served=450.0)]

    throughput = window_throughput(rows, measured_for(0, 100))

    assert throughput.input_tokens == 900
    assert throughput.requests_without_recorded_input == 0


def test_window_throughput_turn_with_no_recorded_count_uses_the_servers() -> None:
    rows = [with_input(row(10, 20, tokens=100), recorded=None, served=450.0)]

    throughput = window_throughput(rows, measured_for(0, 100))

    assert throughput.input_tokens == 450
    assert throughput.requests_without_recorded_input == 1


def test_window_throughput_idle_time_skipped_inside_the_window_lengthens_it() -> None:
    rows = [with_input(row(10, 20, tokens=100), recorded=900)]
    # A skip of 100 s inside the window, and one before measuring started, which does not count.
    skips = [(50 * S, 100.0), (5 * S, 400.0)]

    throughput = window_throughput(rows, measured_for(10, 110, idle_skips=skips))

    assert (throughput.window_s, throughput.idle_skipped_s) == (100, 100)
    assert throughput.tokens_per_second == approx(5.0)


def test_window_throughput_failed_request_adds_nothing() -> None:
    rows = [with_input(row(10, 20, failed=True), recorded=900)]

    throughput = window_throughput(rows, measured_for(0, 100))

    assert (throughput.input_tokens, throughput.output_tokens, throughput.requests) == (0, 0, 0)  # fmt: skip


def test_window_throughput_reply_with_no_token_count_adds_nothing() -> None:
    # The server streamed a first token and reported no usage: the checks count that as a failed request.
    no_usage = dataclasses.replace(row(10, 20), replied=False, recorded_input=900)

    throughput = window_throughput([no_usage], measured_for(0, 100))

    assert (throughput.input_tokens, throughput.requests) == (0, 0)


def test_window_throughput_run_that_never_measured_has_none() -> None:
    assert window_throughput([row(0, 10)], LoopRun(lanes=1)) is None
    assert window_throughput([row(0, 10)], None) is None


def quiet(request: RequestRow, *spans_s: tuple[float, float]) -> RequestRow:
    """The request with nothing arriving in the given stretches; with none given, from its sending to its end."""
    spans = spans_s or ((request.start_ns / S, request.end_ns / S),)
    return dataclasses.replace(
        request,
        quiet_spans=tuple((round(a * S), round(b * S)) for a, b in spans),
    )


def test_server_silence_is_the_longest_time_nothing_arrived_on_any_request_in_flight() -> (
    None
):
    rows = [
        quiet(row(0, 100), (0, 10), (40, 70)),
        quiet(row(0, 100, lane=1), (0, 5), (30, 80)),
    ]

    silence = server_silence(rows, measured_for(0, 100))

    assert silence.longest_s == approx(30)
    assert silence.longest_from_s == approx(40)
    assert silence.requests_in_flight == 2


def test_server_silence_chunk_between_two_long_gaps_ends_it() -> None:
    rows = [quiet(row(0, 25), (0, 10), (10, 25))]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(15), approx(10))


def test_server_silence_reply_ending_ends_it() -> None:
    rows = [quiet(row(0, 50), (20, 50)), quiet(row(0, 100, lane=1), (20, 100))]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(50), approx(50))
    assert silence.requests_in_flight == 1


def test_server_silence_time_with_no_request_in_flight_does_not_count() -> None:
    rows = [quiet(row(0, 10)), quiet(row(50, 60))]

    silence = server_silence(rows, measured_for(0, 100))

    assert silence.longest_s == approx(10)


def test_server_silence_counts_the_most_requests_that_were_in_flight_at_one_moment() -> (
    None
):
    # Three requests are sent into the silence and fail with no answer, one after another; one waits throughout.
    rows = [
        quiet(row(0, 100)),
        quiet(row(10, 40, lane=1, failed=True)),
        quiet(row(20, 50, lane=2, failed=True)),
        quiet(row(60, 90, lane=3, failed=True)),
    ]

    silence = server_silence(rows, measured_for(0, 100))

    assert silence.longest_s == approx(100)
    assert silence.requests_in_flight == 3


def test_server_silence_sending_a_request_does_not_end_it() -> None:
    rows = [quiet(row(0, 100)), quiet(row(30, 100, lane=1))]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(100), approx(0))
    assert silence.requests_in_flight == 2


def test_server_silence_request_that_fails_with_no_first_token_does_not_end_it() -> (
    None
):
    rows = [quiet(row(0, 100)), quiet(row(20, 21, lane=1, failed=True))]

    silence = server_silence(rows, measured_for(0, 100))

    assert silence.longest_s == approx(100)


def test_server_silence_refusal_with_an_http_status_is_an_answer_and_ends_it() -> None:
    refused = dataclasses.replace(
        quiet(row(20, 21, lane=1, failed=True)), answered=True
    )
    rows = [quiet(row(0, 100)), refused]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(79), approx(21))


def test_server_silence_refusal_in_a_stream_that_began_before_measuring_ends_it() -> (
    None
):
    # Its first token came before measuring, so it is not in flight; the refusal the server sent later still arrived.
    failed = dataclasses.replace(
        row(-20, 40, lane=1, failed=True, first_token_s=-10), answered=True
    )
    rows = [quiet(row(0, 100)), failed]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(60), approx(40))


def test_server_silence_reply_that_fails_later_was_arriving_until_its_last_chunk() -> (
    None
):
    # The server stops at 300 s. One reply was being written until then and fails at its timeout, at 900 s; the
    # other had its last chunk at 287 s and goes on when the server is back, at 1,022 s.
    failed = dataclasses.replace(
        quiet(row(250, 900, lane=1, failed=True, first_token_s=278), (250, 278), (300, 900)),
        content_end_ns=300 * S,
    )  # fmt: skip
    rows = [quiet(row(0, 1100), (287, 1022)), failed]

    silence = server_silence(rows, measured_for(0, 3600))

    assert (silence.longest_s, silence.longest_from_s) == (approx(722), approx(300))
    # Both were waiting through its first ten minutes, though one had failed by its end.
    assert silence.requests_in_flight == 2


@pytest.mark.parametrize(
    ("sent_s", "chunk_s", "failed_s", "silences"),
    [
        param(0, 50, 50, (50, 0), id="its-only-chunk-came-as-it-failed"),
        param(10, 10, 50, (90, 10), id="its-only-chunk-came-as-it-was-sent"),
        param(10, 5, 50, (90, 10), id="its-only-chunk-is-timed-before-it-was-sent"),
    ],
)
def test_server_silence_single_chunk_of_a_reply_that_failed_ends_it(
    sent_s: float, chunk_s: float, failed_s: float, silences: tuple[float, float]
) -> None:
    failed = RequestRow.from_export(
        export_row(
            error={"code": None, "type": "ClientPayloadError", "message": "cut"},
            metrics={},
            lane=1,
            request_start_ns=sent_s * S,
            request_end_ns=failed_s * S,
            first_token_ns=chunk_s * S,
            last_content_ns=chunk_s * S,
        )
    )
    rows = [quiet(row(0, 100)), failed]

    silence = server_silence(rows, measured_for(0, 100))

    longest_s, from_s = silences
    assert (silence.longest_s, silence.longest_from_s) == (approx(longest_s), approx(from_s))  # fmt: skip


def test_server_silence_failed_request_is_left_out_after_its_first_token() -> None:
    # A file from an earlier client holds no chunk of a failed request after its first: it can neither show a
    # silence nor end one.
    failed = quiet(row(0, 100, lane=1, failed=True, first_token_s=10), (0, 10))
    rows = [quiet(row(0, 100)), failed]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(90), approx(10))
    assert silence.requests_in_flight == 1


def test_server_silence_span_that_reaches_past_its_request_counts_only_while_it_is_in_flight() -> (
    None
):
    # Another request has chunks arriving throughout, so nothing here is a silence.
    rows = [quiet(row(0, 10), (0, 5), (5, 12)), row(0, 20, lane=1)]

    silence = server_silence(rows, measured_for(0, 20))

    assert silence.longest_s == 0


def test_server_silence_first_token_timed_before_its_request_was_sent_arrives_as_it_is_sent() -> (
    None
):
    # A clock's slip, not a reply from the future: the token ends a silence when its request goes out, not before.
    failed = row(20, 25, lane=1, failed=True, first_token_s=10)
    rows = [quiet(row(0, 50)), failed]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(30), approx(20))
    assert silence.requests_in_flight == 1


def test_server_silence_still_going_when_measuring_stops_counts_what_was_in_flight_then() -> (
    None
):
    # One request fails after measuring has stopped, and the other gets its first chunk later still.
    rows = [
        quiet(row(50, 110, failed=True)),
        quiet(row(60, 150, lane=1), (60, 150)),
    ]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(50), approx(50))
    assert silence.requests_in_flight == 2


def test_server_silence_counts_only_the_time_inside_the_window() -> None:
    rows = [quiet(row(-50, 200))]

    silence = server_silence(rows, measured_for(0, 100))

    assert (silence.longest_s, silence.longest_from_s) == (approx(100), approx(0))


def test_server_silence_with_something_always_arriving_is_zero() -> None:
    silence = server_silence([row(0, 100)], measured_for(0, 100))

    assert silence.longest_s == 0
    assert silence.longest_from_s is None
    assert silence.requests_in_flight is None


def test_server_silence_run_that_never_measured_has_none() -> None:
    assert server_silence([quiet(row(0, 100))], None) is None
    assert server_silence([quiet(row(0, 100))], LoopRun(lanes=1)) is None


def chunked_reply() -> dict[str, Any]:
    """An exported reply of 100 tokens sent at 10 s, with chunks at 10.5, 11.5, 12.5 and 14.5 s, ended at 15 s."""
    return export_row(
        request_end_ns=15 * S,
        metrics={
            "time_to_first_token": {"value": 500.0, "unit": "ms"},
            "output_sequence_length": {"value": 100, "unit": "tokens"},
            "request_latency": {"value": 4500.0, "unit": "ms"},
            "inter_chunk_latency": {"value": [1000.0, 1000.0, 2000.0], "unit": "ms"},
        },
    )


def arrivals_of(*exported: dict[str, Any]) -> OutputArrivals:
    arrivals = OutputArrivals()
    for row in exported:
        arrivals.add(RequestRow.from_export(row), row["metrics"].get("inter_chunk_latency"))  # fmt: skip
    return arrivals


def test_output_arrivals_share_a_replys_tokens_equally_over_its_chunks() -> None:
    arrivals = arrivals_of(chunked_reply())

    # 25 tokens with each of the four chunks: none in the second from 13 s, where no chunk came.
    assert arrivals.rate_over([(10 * S, 11 * S)]) * S == approx(25)
    assert arrivals.rate_over([(12 * S, 14 * S)]) * S == approx(12.5)
    assert arrivals.rate_over([(13 * S, 14 * S)]) == 0
    assert arrivals.rate_over([(10 * S, 15 * S)]) * S == approx(20)


def test_output_arrivals_rate_is_taken_over_the_spans_together() -> None:
    arrivals = arrivals_of(chunked_reply())

    # 50 tokens in the two seconds that hold the first and the last chunk.
    assert arrivals.rate_over([(10 * S, 11 * S), (14 * S, 15 * S)]) * S == approx(25)


def test_output_arrivals_within_a_second_output_is_taken_to_arrive_evenly() -> None:
    arrivals = arrivals_of(chunked_reply())

    assert arrivals.rate_over([(10 * S, 10 * S + S // 2)]) * S == approx(25)


def test_output_arrivals_reply_of_one_chunk_arrives_with_it() -> None:
    whole = export_row(
        request_end_ns=15 * S,
        metrics={
            "time_to_first_token": {"value": 4500.0, "unit": "ms"},
            "output_sequence_length": {"value": 100, "unit": "tokens"},
            "request_latency": {"value": 4500.0, "unit": "ms"},
        },
    )

    arrivals = arrivals_of(whole)

    assert arrivals.rate_over([(10 * S, 14 * S)]) == 0
    assert arrivals.rate_over([(14 * S, 15 * S)]) * S == approx(100)


def test_output_arrivals_span_that_cuts_through_a_reply_holds_only_the_chunks_inside_it() -> (
    None
):
    arrivals = arrivals_of(chunked_reply())

    # The reply runs from 10.5 to 14.5 s. A span that ends at 12 s holds its first two chunks, one that begins
    # there its last two.
    assert arrivals.rate_over([(0, 12 * S)]) * 12 * S == approx(50)
    assert arrivals.rate_over([(12 * S, 60 * S)]) * 48 * S == approx(50)


def test_output_arrivals_chunk_that_the_gaps_put_before_the_sending_counts_at_the_sending() -> (
    None
):
    # Gaps that add up to more than the reply lasted, as a clock's drift can make them: two chunks fall before the
    # request was sent, at 10 s.
    drifted = chunked_reply()
    drifted["metrics"]["inter_chunk_latency"] = {"value": [3000.0, 3000.0, 2000.0], "unit": "ms"}  # fmt: skip

    arrivals = arrivals_of(drifted)

    assert arrivals.rate_over([(0, 10 * S)]) == 0
    assert arrivals.rate_over([(10 * S, 11 * S)]) * S == approx(50)


def test_output_arrivals_keep_their_place_at_wall_clock_times() -> None:
    # Times as a real file has them, 1.8e18 ns: a float would be out by hundreds of nanoseconds there.
    at = 1_800_000_000 * S
    reply = chunked_reply()
    reply["metadata"]["request_start_ns"] = at + 10 * S
    reply["metadata"]["request_end_ns"] = at + 15 * S

    arrivals = arrivals_of(reply)

    assert arrivals.rate_over([(at + 10 * S, at + 11 * S)]) * S == approx(25)
    assert arrivals.rate_over([(at + 13 * S, at + 14 * S)]) == 0
    assert arrivals.rate_over([(at + 14 * S, at + 15 * S)]) * S == approx(25)


@pytest.mark.parametrize(
    "gaps",
    [
        param(None, id="no-metric"),
        param({"value": [], "unit": "ms"}, id="empty-list"),
        param({"value": None, "unit": "ms"}, id="null"),
    ],
)  # fmt: skip
def test_output_arrivals_reply_with_no_gaps_arrives_whole_with_its_last_chunk(
    gaps: dict[str, Any] | None,
) -> None:
    exported = chunked_reply()
    arrivals = OutputArrivals()

    arrivals.add(RequestRow.from_export(exported), gaps)

    assert arrivals.rate_over([(10 * S, 14 * S)]) == 0
    assert arrivals.rate_over([(14 * S, 15 * S)]) * S == approx(100)


@pytest.mark.parametrize(
    ("values", "unit"),
    [
        param([1.0, 1.0, 2.0], "sec", id="seconds"),
        param([1e9, 1e9, 2e9], "ns", id="nanoseconds"),
    ],
)  # fmt: skip
def test_output_arrivals_read_the_gaps_in_their_unit(
    values: list[float], unit: str
) -> None:
    exported = chunked_reply()
    exported["metrics"]["inter_chunk_latency"] = {"value": values, "unit": unit}

    arrivals = arrivals_of(exported)

    assert arrivals.rate_over([(10 * S, 11 * S)]) * S == approx(25)
    assert arrivals.rate_over([(13 * S, 14 * S)]) == 0


def test_output_arrivals_reply_added_after_a_reading_is_counted_in_the_next() -> None:
    arrivals = arrivals_of(chunked_reply())
    assert arrivals.rate_over([(10 * S, 15 * S)]) * S == approx(20)

    arrivals.add(RequestRow.from_export(chunked_reply()), chunked_reply()["metrics"]["inter_chunk_latency"])  # fmt: skip

    assert arrivals.rate_over([(10 * S, 15 * S)]) * S == approx(40)


def test_output_arrivals_failed_request_adds_nothing() -> None:
    failed = export_row(error={"code": 500, "type": "Internal Server Error", "message": ""}, metrics={})  # fmt: skip

    arrivals = arrivals_of(failed)

    assert arrivals.rate_over([(0, 100 * S)]) == 0


def test_read_request_rows_tells_the_arrivals_of_each_profiling_reply(
    tmp_path: Path,
) -> None:
    warmup = chunked_reply()
    warmup["metadata"]["benchmark_phase"] = "warmup"
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes(
        orjson.dumps(chunked_reply()) + b"\n" + orjson.dumps(warmup) + b"\n"
    )
    arrivals = OutputArrivals()

    rows = list(read_request_rows(requests_file, arrivals))

    assert len(rows) == 1
    assert arrivals.rate_over([(10 * S, 15 * S)]) * S == approx(20)
