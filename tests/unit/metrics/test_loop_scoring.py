# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import approx, param

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import FirstTokenWaits
from aiperf.metrics.loop_scoring import (
    RequestRow,
    check_first_token_wait,
    first_token_waits,
    pooled_speed,
    score_export,
    tokens_inside,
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
    """A request; by default its first token arrives as it is sent."""
    first = None if failed else (start_s if first_token_s is None else first_token_s)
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


def test_from_export_failed_request_keeps_its_waiting_and_has_no_tokens() -> None:
    failed = RequestRow.from_export(export_row(error={"message": "boom"}, metrics={}))

    assert failed.failed
    assert (failed.end_ns - failed.start_ns, failed.output_tokens) == (2 * S, 0.0)
    assert failed.first_token_ns is None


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


def test_score_export_reads_the_requests_file(tmp_path: Path) -> None:
    requests_file = tmp_path / "profile_export.jsonl"
    lines = [export_row(), export_row(benchmark_phase="warmup")]
    requests_file.write_bytes(b"\n".join(orjson.dumps(line) for line in lines) + b"\n")

    score = score_export(requests_file, window=None)

    # One profiling reply: 100 tokens in 2 s.
    assert score.pooled_speed.slice_requests.tokens_per_second == approx(50.0)
    assert [check.name for check in score.checks] == ["first_token_wait"]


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
    assert (waits.over_flag, waits.over_invalid) == (0, 0)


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
    assert waits.longest_s == approx(605)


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
    assert (waits.over_flag, waits.over_invalid) == (2, 0)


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


def test_first_token_waits_failure_just_before_sending_stops_waits_until_it_stops() -> (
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

    assert waits.longest_after_first_s == approx(5)


def test_first_token_waits_request_still_waiting_when_sending_stops_counts_to_its_own_end() -> (
    None
):
    rows = [row(0, 10, lane=0), row(3000, 3900, failed=True, lane=0)]

    waits = first_token_waits(rows, window(0, 3600))

    assert waits.longest_after_first_s == approx(900)


def test_first_token_waits_export_that_names_no_lane_has_none() -> None:
    rows = [row(0, 10, lane=0), row(0, 10, lane=None)]

    assert first_token_waits(rows, window=None) is None


@pytest.mark.parametrize(
    ("longest_after_first_s", "status"),
    [
        param(300.0, RunCheckStatus.OK, id="five-minutes-is-ok"),
        param(300.5, RunCheckStatus.WARN, id="over-five-minutes-flags"),
        param(600.0, RunCheckStatus.WARN, id="ten-minutes-flags"),
        param(600.5, RunCheckStatus.FAIL, id="over-ten-minutes-is-invalid"),
        param(None, RunCheckStatus.UNAVAILABLE, id="no-second-request"),
    ],
)  # fmt: skip
def test_check_first_token_wait_grades_the_longest_wait_after_each_lanes_first(
    longest_after_first_s: float | None, status: RunCheckStatus
) -> None:
    waits = FirstTokenWaits(longest_after_first_s=longest_after_first_s)

    assert check_first_token_wait(waits).status == status


def test_check_first_token_wait_export_that_names_no_lane_is_unavailable() -> None:
    assert check_first_token_wait(None).status == RunCheckStatus.UNAVAILABLE
