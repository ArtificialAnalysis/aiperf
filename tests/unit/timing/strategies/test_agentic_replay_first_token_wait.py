# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cap on the wait for a first token while a loop run measures, through the real runner and issuer."""

import asyncio

import pytest
from pytest import param

from aiperf.common.scenario.base import LoopRules
from tests.unit.timing.strategies.test_agentic_replay_spread_start import (
    RELEASE_S,
    RULES,
    USERS,
    LoopRun,
)

pytestmark = [
    pytest.mark.looptime,
    pytest.mark.usefixtures("time_traveler_no_patch_sleep"),
]

CAP_S = 100
FOREVER_S = 100_000
# Measures for a set time, from 120 s after the release.
TIMED = RULES.model_copy(
    update={"first_token_wait_cap_seconds": CAP_S, "measure_for_seconds": 400}
)
# Too few users for that: measures each user's slice, from the release.
SLICES = TIMED.model_copy(update={"measure_for_from_users": USERS + 1})


def seconds_since_release() -> float:
    return asyncio.get_running_loop().time() - RELEASE_S


@pytest.mark.parametrize(
    "rules, turn, stops_s",
    [
        param(SLICES, ("main-2", 1), CAP_S, id="main-session"),
        param(SLICES, ("sub-2", 0), CAP_S, id="subagent"),
        # Sent 14 s after the release, it waits before measuring too, and that part does not count.
        param(TIMED, ("main-2", 1), 120 + CAP_S, id="sent-before-measuring"),
    ],
)  # fmt: skip
async def test_request_without_a_first_token_stops_the_run_soon_after_the_cap(
    rules: LoopRules, turn: tuple[str, int], stops_s: float
) -> None:
    run = LoopRun(rules=rules)
    run.server.slow_turns[turn] = (FOREVER_S, 0)
    await asyncio.sleep(RELEASE_S)
    strategy = run.strategy

    await run.finished

    assert strategy.run_stop.reason == "first_token_wait_cap"
    assert "lane 2 has waited" in strategy.run_stop.detail
    assert stops_s < seconds_since_release() < stops_s + 25
    assert strategy.loop_slice_times().loop_run.window.ended_by == "stop"


@pytest.mark.parametrize(
    "rules, turn, answer",
    [
        param(SLICES, ("main-2", 1), (1, 3 * CAP_S), id="silent-inside-the-reply"),
        param(SLICES, ("main-2", 1), (CAP_S - 1, 1), id="first-token-just-in-time"),
        param(SLICES, ("main-2", 1), (None, 1), id="failed-without-a-first-token"),
        param(TIMED, ("main-2", 1), (120 + CAP_S / 2, 1), id="waits-mostly-before-measuring"),
        param(SLICES.model_copy(update={"first_token_wait_cap_seconds": None}), ("main-2", 1), (3 * CAP_S, 1), id="no-cap"),
    ],
)  # fmt: skip
async def test_run_goes_on_when_no_wait_for_a_first_token_passed_the_cap(
    rules: LoopRules, turn: tuple[str, int], answer: tuple[float | None, float]
) -> None:
    run = LoopRun(rules=rules)
    run.server.slow_turns[turn] = answer
    await asyncio.sleep(RELEASE_S)
    strategy = run.strategy

    await run.finished

    assert turn not in run.server.slow_turns
    assert strategy.run_stop is None
    assert strategy.loop_slice_times().loop_run.window.ended_by in ("time", "slices")
    assert not strategy._waiting_for_first_token


async def test_first_requests_that_wait_past_the_cap_before_measuring_do_not_stop_the_run() -> (
    None
):
    run = LoopRun(rules=SLICES.model_copy(update={"first_token_wait_cap_seconds": 15}))
    await asyncio.sleep(RELEASE_S)
    strategy = run.strategy

    await run.finished

    assert strategy.run_stop is None


async def test_cancelled_run_is_not_stopped_for_a_request_that_never_came_back() -> (
    None
):
    run = LoopRun(rules=SLICES)
    run.server.slow_turns[("main-2", 1)] = (FOREVER_S, 0)
    await asyncio.sleep(RELEASE_S + CAP_S / 2)
    strategy = run.strategy
    strategy.lifecycle.cancel()

    await asyncio.sleep(2 * CAP_S)

    assert strategy.run_stop is None
    assert strategy._waiting_for_first_token
    run.runner.cancel()


async def test_request_that_waits_when_measuring_ends_does_not_stop_the_run() -> None:
    run = LoopRun(rules=TIMED.model_copy(update={"measure_for_seconds": CAP_S}))
    run.server.slow_turns[("main-2", 1)] = (120 + 3 * CAP_S, 1)
    await asyncio.sleep(RELEASE_S)
    strategy = run.strategy

    await run.finished

    assert strategy.run_stop is None
    assert strategy.loop_slice_times().loop_run.window.ended_by == "time"
