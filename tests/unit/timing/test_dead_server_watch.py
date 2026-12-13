# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.scenario.base import DeadServerStop
from aiperf.timing.dead_server_watch import DeadServerWatch

NEVER = 1_000_000
# Each rule is tested with the other switched off.
IN_A_ROW_ONLY = DeadServerStop(
    failures_in_a_row=20,
    failures_in_a_row_per_user=2,
    span_seconds=120,
    span_min_requests=NEVER,
    span_min_requests_per_user=0,
    span_failed_share=0.5,
)
SPAN_ONLY = DeadServerStop(
    failures_in_a_row=NEVER,
    failures_in_a_row_per_user=0,
    span_seconds=120,
    span_min_requests=20,
    span_min_requests_per_user=2,
    span_failed_share=0.5,
)


def observe_all(
    watch: DeadServerWatch, outcomes: list[bool], at_s: float = 0.0
) -> list[str | None]:
    """Feed requests that all end at the same time; True is a failed request."""
    return [watch.observe(failed, at_s) for failed in outcomes]


@pytest.mark.parametrize(
    "users, limit",
    [
        param(1, 20, id="one-user-keeps-the-floor"),
        param(10, 20, id="ten-users-meet-the-floor"),
        param(64, 128, id="many-users-raise-the-limit"),
    ],
)  # fmt: skip
def test_observe_failures_in_a_row_trips_only_past_limit(
    users: int, limit: int
) -> None:
    watch = DeadServerWatch(IN_A_ROW_ONLY, users=users)

    seen = observe_all(watch, [True] * (limit + 1))

    assert seen[:limit] == [None] * limit
    assert seen[limit] is not None


OVER_TEN_SECONDS = IN_A_ROW_ONLY.model_copy(update={"min_failing_seconds": 10})


def test_observe_failures_in_a_row_that_all_come_at_once_do_not_trip() -> None:
    """A server that refuses every request for a moment fails many in a row without being dead."""
    watch = DeadServerWatch(OVER_TEN_SECONDS, users=1)

    seen = observe_all(watch, [True] * 100, at_s=50.0)

    assert seen == [None] * 100


def test_observe_failures_in_a_row_trip_once_they_have_lasted_the_time() -> None:
    watch = DeadServerWatch(OVER_TEN_SECONDS, users=1)
    observe_all(watch, [True] * 100, at_s=50.0)

    still_short = watch.observe(True, 59.9)
    lasted = watch.observe(True, 60.0)

    assert still_short is None
    assert lasted == "102 requests in a row failed over 10.0 s, more than 20"


def test_observe_failures_in_a_row_are_timed_from_the_first_after_a_success() -> None:
    watch = DeadServerWatch(OVER_TEN_SECONDS, users=1)
    observe_all(watch, [True] * 30, at_s=0.0)
    watch.observe(False, 20.0)

    seen = observe_all(watch, [True] * 30, at_s=25.0)

    assert seen == [None] * 30


def test_observe_span_whose_failures_all_come_at_once_does_not_trip() -> None:
    watch = DeadServerWatch(
        SPAN_ONLY.model_copy(update={"min_failing_seconds": 10}), users=1
    )
    observe_all(watch, [False] * 5, at_s=0.0)

    at_once = observe_all(watch, [True] * 40, at_s=50.0)
    ten_seconds_on = watch.observe(True, 60.0)

    assert at_once == [None] * 40
    assert ten_seconds_on is not None


def test_observe_span_burst_long_after_one_stray_failure_does_not_trip() -> None:
    """The time is counted from when the share went over its limit, not from the span's oldest failure."""
    watch = DeadServerWatch(
        SPAN_ONLY.model_copy(update={"min_failing_seconds": 10}), users=1
    )
    watch.observe(True, 0.0)
    observe_all(watch, [False] * 15, at_s=30.0)

    burst = observe_all(watch, [True] * 17, at_s=60.0)

    assert burst == [None] * 17


def test_observe_span_share_that_fell_back_under_its_limit_starts_its_time_again() -> (
    None
):
    watch = DeadServerWatch(
        SPAN_ONLY.model_copy(update={"min_failing_seconds": 10}), users=1
    )
    observe_all(watch, [False] * 5, at_s=0.0)
    observe_all(watch, [True] * 20, at_s=50.0)
    observe_all(watch, [False] * 30, at_s=55.0)

    back_over = observe_all(watch, [True] * 20, at_s=70.0)

    assert back_over == [None] * 20


def test_observe_success_between_failures_restarts_the_count() -> None:
    watch = DeadServerWatch(IN_A_ROW_ONLY, users=4)

    seen = observe_all(watch, [True] * 20 + [False] + [True] * 20)

    assert seen == [None] * 41


@pytest.mark.parametrize(
    "failed, successes, trips",
    [
        param(11, 9, True, id="more-than-half-failed"),
        param(10, 10, False, id="exactly-half-failed"),
        param(19, 0, False, id="too-few-requests-to-judge"),
    ],
)  # fmt: skip
def test_observe_span_trips_when_most_requests_in_it_failed(
    failed: int, successes: int, trips: bool
) -> None:
    watch = DeadServerWatch(SPAN_ONLY, users=4)

    seen = observe_all(watch, [False] * successes + [True] * failed)

    assert (seen[-1] is not None) is trips


def test_observe_span_forgets_requests_that_ended_before_it() -> None:
    watch = DeadServerWatch(SPAN_ONLY, users=4)
    observe_all(watch, [True] * 15, at_s=0.0)

    seen = observe_all(watch, [True] * 5, at_s=121.0)

    assert seen == [None] * 5


@pytest.mark.parametrize(
    "users, minimum",
    [
        param(4, 20, id="few-users-keep-the-floor"),
        param(64, 128, id="many-users-raise-the-minimum"),
    ],
)  # fmt: skip
def test_observe_span_is_judged_only_once_enough_requests_ended_for_the_users(
    users: int, minimum: int
) -> None:
    watch = DeadServerWatch(SPAN_ONLY, users=users)

    seen = observe_all(watch, [True] * minimum)

    assert seen[:-1] == [None] * (minimum - 1)
    assert seen[-1] is not None


def test_observe_span_reply_that_arrives_after_a_burst_of_failures_does_not_trip() -> (
    None
):
    # The start of a 16-user run: 17 quick rejections, then the first replies come back one by one.
    watch = DeadServerWatch(SPAN_ONLY, users=16)
    observe_all(watch, [True] * 17, at_s=1.0)

    replies = [watch.observe(False, at_s=10.0 + i) for i in range(16)]

    # With the 15th reply, 32 requests have ended and 17 of them failed: the server is answering, not dead.
    assert replies == [None] * 16


def test_observe_span_failure_that_follows_such_replies_still_trips() -> None:
    watch = DeadServerWatch(SPAN_ONLY, users=16)
    observe_all(watch, [True] * 17, at_s=1.0)
    observe_all(watch, [False] * 15, at_s=10.0)

    assert watch.observe(True, at_s=11.0) is not None
