# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
from typing import Any

import pytest
from pytest import approx, param

from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.metrics.loop_scoring import (
    RequestRow,
    pooled_speed,
    tokens_inside,
    window_throughput,
)

S = 1_000_000_000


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
    )


def test_from_export_reads_what_the_checks_grade() -> None:
    exported = export_row(
        reply_end={"max_tokens": 64, "finish_reason": "length"},
        recorded_tokens={"input": 60, "output": 20},
    )
    exported["metrics"] |= {
        "request_latency": {"value": 1500.0, "unit": "ms"},
        "usage_prompt_tokens": {"value": 61, "unit": "tokens"},
    }

    read = RequestRow.from_export(exported)

    assert (read.max_tokens, read.finish_reason) == (64, "length")
    assert (read.recorded_input, read.recorded_output) == (60, 20)
    assert read.content_end_ns == round(11.5 * S)
    assert read.prompt_tokens == 61
    assert read.replied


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


def test_from_export_failed_request_waits_until_it_failed() -> None:
    failed = RequestRow.from_export(
        export_row(
            error={"message": "timed out"},
            metrics={},
            request_end_ns=11 * S,
            request_failed_ns=40 * S,
        )
    )

    speed = pooled_speed(
        [RequestRow.from_export(export_row()), failed], measured_for(0, 100)
    )

    assert failed.end_ns == 40 * S
    # 2 s for the reply and 30 s for the request that timed out.
    assert speed.slice_requests.waiting_s == approx(32.0)


def test_from_export_reply_lasts_until_the_server_closes_it() -> None:
    held_open = RequestRow.from_export(export_row(response_body_eof_ns=15 * S))

    speed = pooled_speed([held_open], measured_for(0, 100))

    assert speed.slice_requests.waiting_s == approx(5.0)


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


def measured_for(start_s: float, end_s: float, **loop_run: Any) -> LoopRun:
    return LoopRun(lanes=1, window=window(start_s, end_s), **loop_run)


def test_pooled_speed_counts_every_request_in_flight_whichever_slice_it_is_in() -> None:
    rows = [
        row(0, 10, tokens=1000, lane=0),
        row(0, 30, tokens=1000, lane=1),
        row(40, 50, tokens=500, lane=1, measured=False),
        row(100, 110, tokens=500, lane=1),
    ]

    speed = pooled_speed(rows, measured_for(0, 100))

    # 2,500 tokens over 50 s of waiting. The last request was sent as measuring ended.
    assert speed.slice_requests.tokens_per_second == approx(50.0)
    assert speed.slice_requests.requests == 3


def test_pooled_speed_counts_only_the_part_of_a_request_inside_the_window() -> None:
    rows = [
        # Half of its 1,000 tokens and the last 10 of its 40 s fall inside.
        row(70, 110, tokens=1000, first_token_s=90),
        # Still waiting for its first token as measuring ends: 10 s, and no tokens.
        row(190, 260, tokens=1000, first_token_s=210),
    ]

    speed = pooled_speed(rows, measured_for(100, 200))

    assert speed.slice_requests.output_tokens == approx(500)
    assert speed.slice_requests.waiting_s == approx(20)


def test_pooled_speed_and_throughput_count_the_same_output_tokens() -> None:
    rows = [
        row(0, 15, tokens=700, first_token_s=3),
        row(12, 40, tokens=900, first_token_s=20, measured=False),
        row(35, 90, tokens=100, first_token_s=48),
    ]
    run = measured_for(10, 50)

    speed, throughput = pooled_speed(rows, run), window_throughput(rows, run)

    assert speed.slice_requests.output_tokens == approx(throughput.output_tokens)


def test_pooled_speed_failed_request_adds_waiting_and_no_tokens() -> None:
    rows = [row(0, 10, tokens=1000), row(10, 20, failed=True)]

    speed = pooled_speed(rows, measured_for(0, 100))

    assert speed.slice_requests.tokens_per_second == approx(50.0)


def test_pooled_speed_two_requests_in_flight_at_once_both_count_their_waiting() -> None:
    # A lane with a subagent: 2,000 tokens while two requests each wait 10 s.
    rows = [row(0, 10, tokens=1000), row(0, 10, tokens=1000)]

    speed = pooled_speed(rows, measured_for(0, 100))

    assert speed.slice_requests.waiting_s == approx(20.0)
    assert speed.slice_requests.tokens_per_second == approx(100.0)


def test_pooled_speed_gives_each_lane_its_share() -> None:
    rows = [
        row(0, 10, tokens=100, lane=0),
        row(0, 10, tokens=300, lane=1),
        row(10, 20, tokens=500, lane=1),
    ]

    agents = pooled_speed(rows, measured_for(0, 100)).agents

    assert [agent.lane for agent in agents] == [0, 1]
    assert agents[0].slice_requests.tokens_per_second == approx(10.0)
    assert agents[1].slice_requests.tokens_per_second == approx(40.0)


@pytest.mark.parametrize(
    "rows, run",
    [
        param([], LoopRun(lanes=1, window=window(0, 100)), id="no-requests"),
        param([row(0, 10, tokens=100)], LoopRun(lanes=1), id="measuring-never-started"),
        param([row(0, 10, tokens=100)], None, id="no-loop-run"),
    ],
)  # fmt: skip
def test_pooled_speed_nothing_measured_has_no_speed(
    rows: list[RequestRow], run: LoopRun | None
) -> None:
    assert pooled_speed(rows, run).slice_requests.tokens_per_second is None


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
