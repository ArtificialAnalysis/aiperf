# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import pytest
from pytest import approx

from aiperf.common.constants import NANOS_PER_SECOND as S
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.metrics.loop_fairness import fairness
from aiperf.metrics.loop_grading import DEFAULT_LEVELS, check_fairness
from aiperf.metrics.loop_scoring import RequestRow

HOUR = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")


def sent(user: int, index: int, *, first_s: float = 10, write_s: float = 10, start_s: float | None = None, **fields: object) -> RequestRow:  # fmt: skip
    """One request of a conversation of its own: a prompt of 1,000 tokens, and 100 written back."""
    start_ns = round((index * 100 if start_s is None else start_s) * S)
    values = {"conversation_id": f"{user}-{index}", "recorded_input": 1000, "output_tokens": 100.0, "failed": False} | fields  # fmt: skip
    return RequestRow(
        lane=user,
        measured=True,
        start_ns=start_ns,
        end_ns=start_ns + round((first_s + write_s) * S),
        first_token_ns=None if values["failed"] else start_ns + round(first_s * S),
        **values,
    )


def run_of(users: int, slow: dict[int, float] | None = None) -> list[RequestRow]:
    """20 like requests from each user, those of the ``slow`` ones taking that many times as long."""
    slow = slow or {}
    return [
        sent(user, i, first_s=10 * slow.get(user, 1), write_s=10 * slow.get(user, 1))
        for user in range(users)
        for i in range(20)
    ]


def test_fairness_users_served_alike_score_a_hundred() -> None:
    served = fairness(run_of(8), HOUR)

    assert (served.score, served.slowest_user_pct, served.users) == (approx(100), approx(100), 8)  # fmt: skip


@pytest.mark.parametrize(
    ("users", "slow", "score"),
    [
        # With a share p of the users s times as slow: 100 / (1 + p (1 - p) (s + 1/s - 2)).
        pytest.param(4, {1: 3}, 80.0, id="one-of-four-three-times-as-slow"),
        pytest.param(16, dict.fromkeys(range(8), 2), 88.89, id="half-of-them-twice-as-slow"),
        pytest.param(32, {4: 5, 9: 5}, 84.21, id="two-of-32-five-times-as-slow"),
        pytest.param(256, {7: 10}, 96.95, id="one-of-256-ten-times-as-slow-hardly-shows"),
    ],
)  # fmt: skip
def test_fairness_falls_with_how_many_are_slowed_and_how_much(
    users: int, slow: dict[int, float], score: float
) -> None:
    served = fairness(run_of(users, slow), HOUR)

    assert served.score == approx(score, abs=0.01)
    assert served.slowest_user in slow
    assert served.slowest_user_pct == approx(100 / max(slow.values()), rel=0.4)


def test_fairness_server_that_is_slow_for_everyone_is_not_unfair() -> None:
    assert fairness(run_of(8, dict.fromkeys(range(8), 9)), HOUR).score == approx(100)


def test_fairness_allows_for_longer_prompts_and_longer_replies() -> None:
    # User 0 sends prompts ten times as long and gets replies ten times as long, and waits ten times as long.
    heavy = {"first_s": 100, "write_s": 100, "recorded_input": 10_000, "output_tokens": 1000.0}  # fmt: skip
    rows = [sent(0, i, **heavy) for i in range(30)]
    rows += [sent(user, i) for user in range(1, 11) for i in range(30)]

    assert fairness(rows, HOUR).score == approx(100)


def test_fairness_prompt_the_server_already_holds_is_expected_to_be_quick() -> None:
    # Every user sends one long conversation, 10,000 tokens more each turn. User 3's follow-on turns take as long as
    # reading the whole prompt again would: the server dropped its cache, and only its.
    rows = [
        sent(
            user,
            i,
            conversation_id=str(user),
            recorded_input=10_000 * (i + 1),
            first_s=i + 1 if user == 3 else 1,
        )  # fmt: skip
        for user in range(8)
        for i in range(30)
    ]

    served = fairness(rows, HOUR)

    assert (served.slowest_user, served.score < 100) == (3, True)


def test_fairness_waiting_of_failed_requests_counts() -> None:
    rows = run_of(4)
    rows += [sent(2, 50 + i, first_s=200, write_s=0, failed=True, output_tokens=0.0, start_s=10 * i) for i in range(5)]  # fmt: skip

    assert fairness(rows, HOUR).slowest_user == 2


def test_fairness_counts_only_the_waiting_inside_the_window() -> None:
    # User 1's request of 1,000 s is inside the window for its last 20 s.
    window = MeasuringWindow(start_ns=980 * S, end_ns=3600 * S, ended_by="time")
    rows = [sent(user, i, start_s=1000 + 100 * i) for user in range(4) for i in range(20)]  # fmt: skip
    late = sent(1, 99, start_s=0, first_s=500, write_s=500)

    assert fairness([*rows, late], window).score == approx(100, abs=1)


@pytest.mark.parametrize("rows", [[], run_of(1)], ids=["no-requests", "one-user"])
def test_fairness_needs_two_users(rows: list[RequestRow]) -> None:
    assert fairness(rows, HOUR) is None


@pytest.mark.parametrize(
    ("slow", "status"),
    [({3: 3}, RunCheckStatus.OK), ({3: 5}, RunCheckStatus.FAIL)],
    ids=["one-of-16-at-a-third", "one-of-16-at-a-fifth"],
)
def test_check_fairness_fails_below_90_and_names_the_user(
    slow: dict[int, float], status: RunCheckStatus
) -> None:
    check = check_fairness(run_of(16, slow), HOUR, DEFAULT_LEVELS["fairness"])

    assert check.status == status
    assert "The slowest, user 3," in check.detail


@pytest.mark.parametrize("ended_by", ["cancel", "stop", "run_limit", None])
def test_check_fairness_grades_only_a_whole_measurement(
    ended_by: Literal["cancel", "stop", "run_limit"] | None,
) -> None:
    window = ended_by and MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by=ended_by)  # fmt: skip

    check = check_fairness(run_of(4, {1: 9}), window, DEFAULT_LEVELS["fairness"])

    assert (check.status, check.value) == (RunCheckStatus.NOT_APPLICABLE, None)
