# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

import pytest
from pytest import approx

from aiperf.common.constants import NANOS_PER_SECOND as S
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.metrics import loop_fairness
from aiperf.metrics.loop_fairness import fairness
from aiperf.metrics.loop_grading import DEFAULT_LEVELS, check_fairness
from aiperf.metrics.loop_scoring import RequestRow

HOUR = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")


def sent(user: int, index: int, *, first_s: float = 10, write_s: float = 10, start_s: float | None = None, **fields: object) -> RequestRow:  # fmt: skip
    """One request of a conversation of its own: a prompt of 1,000 tokens, and 100 written back. Users count from 10."""
    start_ns = round((index * 10 if start_s is None else start_s) * S)
    values = {"conversation_id": f"{user}-{index}", "recorded_input": 1000, "output_tokens": 100.0, "failed": False, "first_token_ns": start_ns + round(first_s * S)} | fields  # fmt: skip
    return RequestRow(
        lane=10 + user,
        measured=True,
        start_ns=start_ns,
        end_ns=start_ns + round((first_s + write_s) * S),
        **values,
    )


def run_of(users: int, slow: dict[int, float] | None = None) -> list[RequestRow]:
    """Like requests from each user, 512 or more in all, those of the ``slow`` ones taking that many times as long."""
    slow = slow or {}
    each = -(-512 // users)
    return [
        sent(user, i, first_s=2 * slow.get(user, 1), write_s=2 * slow.get(user, 1))
        for user in range(users)
        for i in range(each)
    ]


def mixed_work(user: int, i: int, slow: float = 1) -> RequestRow:
    """Users differ in what they send: the higher the user, the longer its prompts. A server that takes 1 s for each
    1,000 tokens to read and 0.1 s for each token it writes serves them all alike."""
    prompt, tokens = 1000 * (1 + user), 20.0 * (1 + i % 3)
    return sent(user, i, recorded_input=prompt, output_tokens=tokens, first_s=slow * prompt / 1000, write_s=slow * tokens / 10)  # fmt: skip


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
    assert served.slowest_user - 10 in slow


def test_fairness_server_that_is_slow_for_everyone_is_not_unfair() -> None:
    assert fairness(run_of(8, dict.fromkeys(range(8), 9)), HOUR).score == approx(100)


def test_fairness_allows_for_what_each_user_asks() -> None:
    rows = [mixed_work(user, i) for user in range(10) for i in range(60)]

    served = fairness(rows, HOUR)

    assert served.score == approx(100)
    assert served.slowest_user_pct == approx(100)


@pytest.mark.parametrize("slow_user", [0, 4, 9])
def test_fairness_slowed_user_does_not_hide_among_its_own_requests(
    slow_user: int,
) -> None:
    # Each user has a size of prompt to itself, so the slowed one alone sets what its size takes to read. How long
    # its tokens take gives it away: there is one such average for each size of prompt too, but every user writes
    # replies of the same three lengths.
    rows = [sent(user, i, recorded_input=1000 * (1 + (user + i) % 10), first_s=(1 + (user + i) % 10) * (4 if user == slow_user else 1), write_s=4 if user == slow_user else 1) for user in range(10) for i in range(60)]  # fmt: skip

    served = fairness(rows, HOUR)

    # One of ten, four times as slow: 100 / (1 + 0.1 x 0.9 x 2.25).
    assert served.score == approx(83.16, abs=0.05)
    assert served.slowest_user == 10 + slow_user
    assert served.slowest_user_pct == approx(25, abs=0.1)


def longest_prompts_slowed() -> list[RequestRow]:
    """User 9 sends nearly all of the longest prompts, and is served four times as slowly."""
    rows = []
    for user in range(10):
        for i in range(60):
            longest = i % 10 < 8 if user == 9 else i % 30 == 0
            size, slow = 10 if longest else 1, 4 if user == 9 else 1
            rows.append(sent(user, i, recorded_input=1000 * size, first_s=size * slow, write_s=slow))  # fmt: skip
    return rows


def test_fairness_rounds_bring_out_a_user_that_fills_its_own_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slowed = longest_prompts_slowed()

    after_five = fairness(slowed, HOUR).score
    monkeypatch.setattr(loop_fairness, "ROUNDS", 1)
    after_one = fairness(slowed, HOUR).score

    assert after_one > 90 > after_five


def test_fairness_prompt_the_server_already_holds_is_expected_to_be_quick() -> None:
    # Every user sends one long conversation, 1,000 tokens more each turn, and the server reads only what is new: 1 s.
    # User 3's turns take as long as reading the whole prompt again would: the server dropped its cache, and only its.
    rows = [
        sent(
            user,
            i,
            conversation_id=str(user),
            recorded_input=1000 * (i + 1),
            first_s=i + 1 if user == 3 else 1,
            write_s=1,
        )  # fmt: skip
        for user in range(8)
        for i in range(64)
    ]

    served = fairness(rows, HOUR)

    assert served.slowest_user == 13
    # 64 turns of 1 s and 1 s, against 64 of 1 s and as many as 1 to 64 s.
    assert served.slowest_user_pct == approx(100 * 128 / (64 + sum(range(1, 65))), rel=0.05)  # fmt: skip


def test_fairness_reading_a_long_prompt_is_not_like_adding_to_one_the_server_holds() -> (
    None
):
    # Users 0 to 3 send a new conversation each time, 50,000 tokens and up: 1 s to read each 1,000. The others add
    # 1,000 tokens a turn to one conversation, so their prompts are as long and take 1 s. All are served alike.
    rows = [sent(user, i, recorded_input=50_000 + 1000 * i, first_s=50 + i, write_s=1) for user in range(4) for i in range(64)]  # fmt: skip
    rows += [
        sent(
            user,
            i,
            conversation_id=str(user),
            recorded_input=50_000 + 1000 * i,
            first_s=1 if i else 50,
            write_s=1,
        )  # fmt: skip
        for user in range(4, 8)
        for i in range(64)
    ]

    assert fairness(rows, HOUR).score == approx(100, abs=0.5)


def test_fairness_uses_the_recorded_prompt_size_over_the_servers() -> None:
    # The server says user 2's prompts are ten times as long as they were recorded, to excuse its waits.
    rows = [
        sent(
            user,
            i,
            first_s=8 if user == 2 else 2,
            write_s=2,
            prompt_tokens=10_000 if user == 2 else 1000,
        )  # fmt: skip
        for user in range(8)
        for i in range(64)
    ]

    assert fairness(rows, HOUR).slowest_user_pct == approx(40, abs=0.5)


def test_fairness_failed_request_waited_to_its_end() -> None:
    rows = run_of(4)
    rows += [sent(2, 500 + i, first_s=0, write_s=200, failed=True, output_tokens=0.0, first_token_ns=None, start_s=10 * i) for i in range(5)]  # fmt: skip

    served = fairness(rows, HOUR)

    assert served.slowest_user == 12
    # 128 requests of 4 s, and 1,000 s more that brought nothing, against 128 of 4 s. The five are of the same size
    # as the rest, so each is expected to take 2 s to its first token and no more.
    assert served.slowest_user_pct == approx(100 * (512 + 10) / 1512, rel=0.02)


def test_fairness_request_across_an_edge_of_the_window_counts_for_its_part_inside() -> (
    None
):
    # Every request takes 600 s. Those of user 0 are half in at either edge of the hour, the others' all inside.
    rows = [sent(user, i, start_s=600 * i, first_s=300, write_s=300) for user in range(1, 90) for i in range(6)]  # fmt: skip
    rows += [sent(0, i, start_s=600 * i - 300, first_s=300, write_s=300) for i in range(7)]  # fmt: skip

    served = fairness(rows, HOUR)

    assert (served.fastest_user_pct, served.slowest_user_pct) == (approx(100), approx(100))  # fmt: skip


@pytest.mark.parametrize(
    "rows",
    [[], run_of(1), run_of(2)[: loop_fairness.LEAST_REQUESTS - 1]],
    ids=["no-requests", "one-user", "too-few-requests"],
)
def test_fairness_is_not_told_from_too_little(rows: list[RequestRow]) -> None:
    assert fairness(rows, HOUR) is None


@pytest.mark.parametrize("ended_by", ["time", "slices"])
@pytest.mark.parametrize(
    ("slow", "status"),
    [({3: 3}, RunCheckStatus.OK), ({3: 5}, RunCheckStatus.FAIL)],
    ids=["one-of-16-at-a-third", "one-of-16-at-a-fifth"],
)
def test_check_fairness_fails_below_90_and_names_the_user(
    slow: dict[int, float], status: RunCheckStatus, ended_by: Literal["time", "slices"]
) -> None:
    window = HOUR.model_copy(update={"ended_by": ended_by})

    check = check_fairness(run_of(16, slow), window, DEFAULT_LEVELS["fairness"])

    assert check.status == status
    assert "Furthest from the rest is user 13, served at" in check.detail


def test_check_fairness_names_the_user_that_was_served_better_than_the_rest() -> None:
    check = check_fairness(run_of(16, {3: 0.2}), HOUR, DEFAULT_LEVELS["fairness"])

    assert check.status == RunCheckStatus.FAIL
    assert "user 13, served 5.0 times as fast as the user in the middle" in check.detail


@pytest.mark.parametrize("ended_by", ["cancel", "stop", "run_limit", None])
def test_check_fairness_grades_only_a_whole_measurement(
    ended_by: Literal["cancel", "stop", "run_limit"] | None,
) -> None:
    window = ended_by and MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by=ended_by)  # fmt: skip

    check = check_fairness(run_of(4, {1: 9}), window, DEFAULT_LEVELS["fairness"])

    assert (check.status, check.value) == (RunCheckStatus.NOT_APPLICABLE, None)
