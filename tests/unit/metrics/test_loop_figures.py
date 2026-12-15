# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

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
    # 40 tokens in 20 s, and 200 in 10 s: 240 in 30.
    assert (figures.output_speed.mean, figures.output_speed.count) == (approx(8), 2)


def test_request_figures_field_no_reply_has_is_left_out() -> None:
    figures = request_figures([row(0, 10, cached_tokens=None, prompt_tokens=50)], HOUR)

    assert figures.cached_input_tokens is None
    assert figures.input_tokens.mean == 50


@pytest.mark.parametrize("figure", [request_figures, repeat_speed])
def test_figures_of_a_run_that_never_measured_are_none(figure) -> None:
    assert figure([row(0, 10)], None) is None


def test_request_figures_replies_that_arrive_whole_do_not_rule_the_mean_output_speed() -> (
    None
):
    # Each whole reply reads a million tokens a second. The other 99 write 100 tokens in 10 s.
    rows = [row(i * 20, i * 20 + 11, turn=i) for i in range(99)] + [row(5, 6.0001)]

    speed = request_figures(rows, HOUR).output_speed

    assert speed.mean == approx(10.1, rel=0.01)
    assert speed.p50 == approx(10)


def test_request_figures_cached_count_a_server_leaves_out_is_a_count_of_zero() -> None:
    rows = [row(0, 10, cached_tokens=None), row(20, 30, cached_tokens=900)]

    assert request_figures(rows, HOUR).cached_input_tokens.mean == 450


def served(*, first: int, again: int, start_s: float, repeats_take_s: float = 40) -> list[RequestRow]:  # fmt: skip
    """From ``start_s``: turns sent for the first time, 40 s each, and repeats of the run's first turns."""
    new = [row(start_s + i, start_s + i + 40, turn=1000 * int(start_s) + i) for i in range(first)]  # fmt: skip
    old = [row(start_s + 100 + i, start_s + 100 + i + repeats_take_s, turn=i) for i in range(again)]  # fmt: skip
    return new + old


def test_repeat_speed_server_twice_as_fast_on_repeats_reads_two() -> None:
    repeats = repeat_speed(served(first=120, again=120, start_s=0, repeats_take_s=20), HOUR)  # fmt: skip

    assert repeats.ratio == approx(2)
    assert (repeats.compared_waiting_s, repeats.compared_requests) == (approx(2400), 120)  # fmt: skip
    assert repeats.compared_pct == 100
    assert repeats.share_of_waiting_pct == approx(100 / 3)


def test_repeat_speed_compares_within_periods_and_not_over_the_hour() -> None:
    # The whole server is four times as fast in the second period, where most repeats are. That favours none of them.
    slow = served(first=100, again=40, start_s=0)
    fast = [replace(r, end_ns=r.start_ns + 10 * S) for r in served(first=150, again=100, start_s=600)]  # fmt: skip

    assert repeat_speed(slow + fast, HOUR).ratio == approx(1)


def test_repeat_speed_says_how_much_of_the_repeats_it_could_compare() -> None:
    # As on a fast server: after the first period nothing is new, and the repeats there are twice as fast unseen.
    rows = served(first=120, again=120, start_s=0)
    for period in range(2, 6):
        rows += served(first=0, again=120, start_s=300 * period, repeats_take_s=20)

    repeats = repeat_speed(rows, HOUR)

    assert repeats.ratio == approx(1)
    assert repeats.compared_pct == approx(100 / 3)


@pytest.mark.parametrize(
    ("again", "take_s"),
    [pytest.param(120, 5, id="many-short-ones"), pytest.param(3, 400, id="three-long-ones")],
)  # fmt: skip
def test_repeat_speed_gives_no_ratio_that_would_rest_on_little(
    again: int, take_s: float
) -> None:
    repeats = repeat_speed(served(first=150, again=again, start_s=0, repeats_take_s=take_s), HOUR)  # fmt: skip

    assert repeats.ratio is None
    assert repeats.compared_requests == again


def test_repeat_speed_turn_first_sent_before_measuring_is_a_repeat_after_it() -> None:
    window = MeasuringWindow(start_ns=100 * S, end_ns=400 * S, ended_by="time")
    rows = [row(10, 20, turn=0), row(110, 120, turn=0), row(130, 140, turn=1)]

    assert repeat_speed(rows, window).share_of_waiting_pct == approx(50)


def test_repeat_speed_run_with_no_repeats_has_none() -> None:
    assert repeat_speed([row(i * 20, i * 20 + 10, turn=i) for i in range(5)], HOUR) is None  # fmt: skip
