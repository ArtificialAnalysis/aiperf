# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long the phase runner waits for requests in flight once a loop has stopped or finished."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import CreditPhaseStats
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


def runner_at_its_limit_with_requests_out(sent: int, back: int) -> PhaseRunner:
    """A runner whose run limit and grace period have passed with ``sent - back`` requests still out."""
    publisher, router = MagicMock(), MagicMock()
    for name in ("publish_phase_complete", "publish_progress", "publish_credits_complete"):  # fmt: skip
        setattr(publisher, name, AsyncMock())
    router.cancel_all_credits = AsyncMock()
    runner = make_runner(
        cfg(dur=1.0),
        MagicMock(),
        publisher,
        router,
        mock_conc_mgr(),
        mock_cancel_policy(),
        mock_callback(),
    )
    runner._progress.create_stats = MagicMock(
        return_value=CreditPhaseStats(
            phase=CreditPhase.PROFILING,
            start_ns=1,
            sent_end_ns=2,
            requests_end_ns=3,
            final_requests_sent=sent,
            requests_sent=sent,
            requests_completed=back,
            requests_cancelled=0,
            final_requests_completed=back,
            final_requests_cancelled=sent - back,
            final_request_errors=0,
            final_sent_sessions=1,
            final_completed_sessions=1,
            final_cancelled_sessions=0,
        )
    )
    runner._lifecycle.start()
    runner._lifecycle.mark_sending_complete()
    return runner


async def test_cancelled_requests_that_report_back_end_the_wait_though_subagent_work_is_pending(
    time_traveler_no_patch_sleep,
) -> None:
    """The requests in flight at the limit are cancelled and report back at once. A parent is still waiting on a
    subagent whose paused turn was dropped when sending stopped, so the 'all returned' event is never set for
    them. Before, the wait ran its full 10 s and logged that credits may be stuck."""
    runner = runner_at_its_limit_with_requests_out(sent=756, back=755)
    runner._progress.check_all_returned_or_cancelled = MagicMock(return_value=False)
    runner.error = MagicMock()

    # One request out when the wait begins; then it reports back, and the event stays unset.
    with (
        patch.object(
            runner, "_wait_for_event_with_timeout", new=AsyncMock(return_value=True)
        ),
        patch.object(
            type(runner._progress), "in_flight", new_callable=PropertyMock
        ) as in_flight,
    ):
        in_flight.side_effect = [1, 0]
        await asyncio.wait_for(runner._wait_for_returning_complete(MagicMock()), 5)

    runner._credit_router.cancel_all_credits.assert_awaited_once()
    runner.error.assert_not_called()
    runner._concurrency_manager.release_stuck_slots.assert_not_called()
    assert runner._progress.all_credits_returned_event.is_set()


async def test_cancelled_request_that_never_reports_back_still_ends_the_wait_with_an_error(
    time_traveler_no_patch_sleep,
) -> None:
    runner = runner_at_its_limit_with_requests_out(sent=756, back=755)
    runner._progress.check_all_returned_or_cancelled = MagicMock(return_value=False)
    runner.error = MagicMock()

    with (
        patch.object(
            runner, "_wait_for_event_with_timeout", new=AsyncMock(return_value=True)
        ),
        patch.object(
            type(runner._progress), "in_flight", new_callable=PropertyMock
        ) as in_flight,
    ):
        in_flight.return_value = 1
        await asyncio.wait_for(runner._wait_for_returning_complete(MagicMock()), 60)

    runner.error.assert_called_once()
    assert "cancelled credits to return" in runner.error.call_args.args[0]
    assert runner._progress.all_credits_returned_event.is_set()


async def test_wait_after_a_cancel_counts_a_subagents_request_sent_after_sending_stopped(
    time_traveler_no_patch_sleep,
) -> None:
    # On a run ended by a session count, a subagent's request can go out after the count of sent requests is
    # frozen. Completed plus cancelled then reaches that frozen count while such a request is still out.
    runner = runner_at_its_limit_with_requests_out(sent=10, back=9)
    runner._progress.check_all_returned_or_cancelled = MagicMock(
        side_effect=[False, True, True, True]
    )
    runner.error = MagicMock()
    looks: list[int] = []

    def still_out() -> int:
        looks.append(1)
        return 3 if len(looks) < 4 else 0

    with (
        patch.object(
            runner, "_wait_for_event_with_timeout", new=AsyncMock(return_value=True)
        ),
        patch.object(
            type(runner._progress), "in_flight", new_callable=PropertyMock
        ) as in_flight,
    ):
        in_flight.side_effect = still_out
        await asyncio.wait_for(runner._wait_for_returning_complete(MagicMock()), 5)

    # The wait went on until the requests still out had reported back.
    assert len(looks) == 4
    runner.error.assert_not_called()
