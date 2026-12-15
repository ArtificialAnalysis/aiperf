# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import approx

from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.metrics.loop_figures import repeat_speed, request_figures
from aiperf.metrics.loop_scoring import RequestRow

S = 1_000_000_000
HOUR = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")


def row(start_s: float, end_s: float, tokens: float = 101, *, turn: int = 0, conversation: str = "c", **fields: object) -> RequestRow:  # fmt: skip
    """A reply whose first token comes a second after it is sent."""
    values = {
        "lane": 0, "measured": True, "failed": False, "first_token_ns": round((start_s + 1) * S),
        "conversation_id": conversation, "turn_index": turn,
    } | fields  # fmt: skip
    return RequestRow(start_ns=round(start_s * S), end_ns=round(end_s * S), output_tokens=tokens, **values)  # fmt: skip


def test_request_figures_count_every_reply_in_flight_while_measuring_each_whole() -> (
    None
):
    window = MeasuringWindow(start_ns=100 * S, end_ns=200 * S, ended_by="time")
    rows = [
        row(90, 111, 41),  # on its way as measuring starts: counted whole
        row(150, 161, 201, measured=False),  # past its user's slice
        row(10, 20),  # over before measuring
        row(120, 121, 0, failed=True, replied=False, first_token_ns=None),
    ]

    figures = request_figures(rows, window)

    assert figures.requests == 2
    assert figures.duration_s.mean == approx(16)
    assert figures.output_tokens.p50 == approx(121)
    # 40 tokens in 20 s, and 200 in 10 s.
    assert (figures.output_speed.mean, figures.output_speed.count) == (approx(11), 2)


def test_request_figures_field_no_reply_has_is_left_out() -> None:
    figures = request_figures([row(0, 10, cached_tokens=None, prompt_tokens=50)], HOUR)

    assert figures.cached_input_tokens is None
    assert figures.input_tokens.mean == 50


@pytest.mark.parametrize("figure", [request_figures, repeat_speed])
def test_figures_of_a_run_that_never_measured_are_none(figure) -> None:
    assert figure([row(0, 10)], None) is None


def test_repeat_speed_server_twice_as_fast_on_repeats_reads_two() -> None:
    first = [row(i * 20, i * 20 + 10, turn=i) for i in range(10)]
    again = [row(i * 20 + 5, i * 20 + 10, turn=i, lane=1, measured=False, conversation="c") for i in range(10)]  # fmt: skip

    repeats = repeat_speed(first + again, HOUR)

    assert repeats.ratio == approx(2)
    assert (repeats.periods, repeats.compared_waiting_s) == (1, approx(50))
    assert repeats.share_of_waiting_pct == approx(100 / 3)


def test_repeat_speed_compares_within_periods_and_not_over_the_hour() -> None:
    # The whole server is three times as fast in the second period, where the repeats are. That is no favour to them.
    slow = [row(i * 20, i * 20 + 30, turn=i) for i in range(10)]
    slow += [row(5, 35, turn=0)]
    fast = [row(400 + i * 20, 410 + i * 20, turn=20 + i) for i in range(2)]
    fast += [row(405 + i * 20, 415 + i * 20, turn=i) for i in range(10)]

    assert repeat_speed(slow + fast, HOUR).ratio == approx(1)


def test_repeat_speed_turn_first_sent_before_measuring_is_a_repeat_after_it() -> None:
    window = MeasuringWindow(start_ns=100 * S, end_ns=400 * S, ended_by="time")
    rows = [row(10, 20, turn=0), row(110, 120, turn=0), row(130, 140, turn=1)]

    assert repeat_speed(rows, window).share_of_waiting_pct == approx(50)


def test_repeat_speed_run_with_no_repeats_has_none() -> None:
    assert repeat_speed([row(i * 20, i * 20 + 10, turn=i) for i in range(5)], HOUR) is None  # fmt: skip
