# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long the phase runner waits for requests in flight once a loop has stopped or finished."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.credit.structs import TurnToSend
from aiperf.timing.phase.runner import PhaseRunner
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from tests.unit.timing.phase.test_runner import (
    cfg,
    make_runner,
    mock_callback,
    mock_cancel_policy,
    mock_conc_mgr,
)
from tests.unit.timing.strategies.test_agentic_replay_loop import (
    HELD_START,
    make_loop_source,
)

pytestmark = pytest.mark.looptime


def runner_with_one_request_in_flight() -> tuple[PhaseRunner, AgenticReplayStrategy]:
    """A real runner (2 h run limit, 30 s grace) and loop strategy, with one request out that never comes back:
    its worker is hung or gone, so a cancel is accepted and nothing returns."""
    publisher, router = MagicMock(), MagicMock()
    for name in (
        "publish_phase_start",
        "publish_phase_baseline_request",
        "publish_phase_sending_complete",
        "publish_phase_complete",
        "publish_progress",
        "publish_credits_complete",
    ):
        setattr(publisher, name, AsyncMock())
    for name in ("send_credit", "cancel_all_credits", "wait_for_workers"):
        setattr(router, name, AsyncMock())
    runner = make_runner(
        cfg(dur=7200.0, grace=30.0, reqs=None, rate=None),
        MagicMock(),
        publisher,
        router,
        mock_conc_mgr(),
        mock_cancel_policy(),
        mock_callback(),
    )
    strategy = AgenticReplayStrategy(
        config=MagicMock(
            phase=CreditPhase.PROFILING,
            concurrency=2,
            agentic_cache_warmup_duration_sec=None,
        ),
        conversation_source=make_loop_source(lanes=2),
        scheduler=runner._scheduler,
        stop_checker=runner._stop_checker,
        credit_issuer=runner._credit_issuer,
        lifecycle=runner._lifecycle,
        run=None,
        progress=runner._progress,
    )
    runner._lifecycle.start()
    runner._progress.increment_sent(
        TurnToSend(
            conversation_id="session-0",
            x_correlation_id="first-request",
            turn_index=0,
            num_turns=4,
        )
    )
    return runner, strategy


async def test_stopped_run_does_not_wait_for_ever_on_a_cancelled_request(
    time_traveler_no_patch_sleep,
) -> None:
    runner, strategy = runner_with_one_request_in_flight()
    strategy.first_requests_out.add(("first-request", 0))
    strategy._end_if_not_settled()  # the first-reply cap fires
    await strategy._stop_task
    await runner._wait_for_sending_complete(strategy)

    # A minute of event-loop time is ample: the wait for a cancelled request is seconds.
    await asyncio.wait_for(runner._wait_for_returning_complete(strategy), timeout=60)

    assert strategy.run_stop.reason == "first_reply_cap"
    assert runner._progress.all_credits_returned_event.is_set()


async def test_loop_that_measured_to_its_end_still_waits_for_requests_in_flight(
    time_traveler_no_patch_sleep,
) -> None:
    runner, strategy = runner_with_one_request_in_flight()
    strategy.conversation_source._loop = HELD_START.model_copy(
        update={"measure_for_seconds": 3600.0}
    )
    strategy.measuring_started_wall_ns = 1_000
    strategy._stop_measuring()  # the measuring time ran out: requests in flight finish and count
    await runner._wait_for_sending_complete(strategy)

    # Well past the grace period and the wait for a cancel, which do not apply here.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            runner._wait_for_returning_complete(strategy), timeout=300
        )
