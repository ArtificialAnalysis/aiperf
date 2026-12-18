# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the records manager keeps of a profiling phase that was cancelled, and how long its results wait for it."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import CreditPhaseStats
from aiperf.common.models.branch_stats import BranchStats
from aiperf.common.models.loop_slice_times import (
    LoopRun,
    LoopSliceTimes,
    MeasuringWindow,
)
from aiperf.credit.messages import (
    CreditPhaseCancelledMessage,
    CreditPhaseCompleteMessage,
    CreditPhaseStartMessage,
)
from aiperf.plugin.enums import AccumulatorType
from aiperf.records.records_manager import (
    CANCELLED_PHASE_RECORD_WAIT_SECONDS,
    RecordsManager,
)
from tests.unit.records.test_records_manager_process_results import (
    _STUB_METRIC_RESULT,
    _make_manager_mock,
    _make_summary_accumulator,
)

S = 1_000_000_000
STATS = CreditPhaseStats(phase=CreditPhase.PROFILING, start_ns=1, was_cancelled=True)
CANCELLED_LOOP = LoopSliceTimes(
    edge_ms=[0.0, 0.0],
    measuring_start_s=72.0,
    loop_run=LoopRun(
        lanes=2,
        window=MeasuringWindow(start_ns=72 * S, end_ns=672 * S, ended_by="cancel"),
        slice_turns=[8, 7],
        slice_turns_before_measuring=[1, 1],
    ),
)


def cancelled(phase: CreditPhase = CreditPhase.PROFILING) -> CreditPhaseCancelledMessage:  # fmt: skip
    """What the timing manager sends of a phase as it cancels it."""
    return CreditPhaseCancelledMessage(
        service_id="timing-manager",
        stats=STATS.model_copy(update={"phase": phase}),
        branch_stats=BranchStats(children_spawned=3, children_completed=2),
        loop_slice_times=CANCELLED_LOOP if phase == CreditPhase.PROFILING else None,
    )


def make_manager() -> RecordsManager:
    """A records manager before any phase has started."""
    manager = RecordsManager.__new__(RecordsManager)
    manager.info, manager.notice, manager.warning = MagicMock(), MagicMock(), MagicMock()  # fmt: skip
    manager._records_tracker = MagicMock()
    manager._dispatch_record = AsyncMock(return_value=[])
    manager._complete_credit_phases = set()
    manager._credits_complete_received = False
    manager._phase_branch_stats = {}
    manager._latest_branch_stats = None
    manager._metric_record_accumulators = [MagicMock()]
    manager.measuring_start_s = manager.run_stop = manager.loop_run = None
    manager._profiling_record_arrived = None
    return manager


async def manager_with_profiling_started() -> RecordsManager:
    manager = make_manager()
    start = CreditPhaseStartMessage.model_construct(
        stats=STATS, config=MagicMock(phase=CreditPhase.PROFILING)
    )
    await manager._on_credit_phase_start(start)
    return manager


async def test_on_credit_phase_cancelled_keeps_the_loop_record_and_branch_counters() -> (
    None
):
    manager = await manager_with_profiling_started()

    await manager._on_credit_phase_cancelled(cancelled())

    assert manager.loop_run == CANCELLED_LOOP.loop_run
    assert manager.measuring_start_s == 72.0
    assert manager.run_stop is None
    assert manager._latest_branch_stats.children_spawned == 3
    # The rates' time base reads the record from the accumulator.
    manager._metric_record_accumulators[0].set_loop_slice_times.assert_called_once_with(
        CANCELLED_LOOP
    )


async def test_on_credit_phase_cancelled_does_not_take_the_phase_for_complete() -> None:
    manager = await manager_with_profiling_started()
    manager._handle_all_records_received_once = AsyncMock()

    await manager._on_credit_phase_cancelled(cancelled())

    # The cancel command writes the results: a phase marked complete would be finalized a second way.
    assert manager._complete_credit_phases == set()
    manager._handle_all_records_received_once.assert_not_awaited()


async def test_wait_for_cancelled_phase_record_ends_as_soon_as_the_record_comes() -> (
    None
):
    manager = await manager_with_profiling_started()

    waiting = asyncio.create_task(manager._wait_for_cancelled_phase_record())
    await asyncio.sleep(0)
    assert not waiting.done()
    await manager._on_credit_phase_cancelled(cancelled())
    await asyncio.wait_for(waiting, timeout=1)

    assert manager.loop_run.window.ended_by == "cancel"
    manager.warning.assert_not_called()


async def test_wait_for_cancelled_phase_record_does_not_wait_when_the_record_is_already_there() -> (
    None
):
    manager = await manager_with_profiling_started()
    await manager._on_credit_phase_cancelled(cancelled())

    await asyncio.wait_for(manager._wait_for_cancelled_phase_record(), timeout=0.01)


async def test_wait_for_cancelled_phase_record_does_not_wait_for_a_phase_that_completed() -> (
    None
):
    manager = await manager_with_profiling_started()
    manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
        total_records=1, final_requests_completed=1
    )
    await manager._on_credit_phase_complete(
        CreditPhaseCompleteMessage(service_id="timing-manager", stats=STATS)
    )

    await asyncio.wait_for(manager._wait_for_cancelled_phase_record(), timeout=0.01)


async def test_wait_for_cancelled_phase_record_does_not_wait_when_profiling_never_started() -> (
    None
):
    manager = make_manager()
    # Cancelled during warmup: the warmup phase's record is not the one the results need.
    await manager._on_credit_phase_cancelled(cancelled(CreditPhase.WARMUP))

    await asyncio.wait_for(manager._wait_for_cancelled_phase_record(), timeout=0.01)

    assert manager.loop_run is None


@pytest.mark.looptime
async def test_wait_for_cancelled_phase_record_gives_up_when_the_record_never_comes() -> (
    None
):
    manager = await manager_with_profiling_started()
    loop = asyncio.get_running_loop()
    started = loop.time()

    await manager._wait_for_cancelled_phase_record()

    assert loop.time() - started == pytest.approx(CANCELLED_PHASE_RECORD_WAIT_SECONDS)
    assert "did not come" in manager.warning.call_args.args[0]


async def test_process_results_cancelled_run_waits_for_the_record_and_carries_it() -> (
    None
):
    accumulator = _make_summary_accumulator([_STUB_METRIC_RESULT])
    manager = _make_manager_mock(
        accumulators={AccumulatorType.METRIC_RESULTS: accumulator}
    )
    manager.measuring_start_s = None
    manager._profiling_record_arrived = asyncio.Event()  # the profiling phase started

    processing = asyncio.create_task(
        manager._process_results(phase=CreditPhase.PROFILING, cancelled=True)
    )
    for _ in range(5):
        await asyncio.sleep(0)
    # The cancel command came first; the timing manager's record of the phase comes after it.
    assert not processing.done()
    record = cancelled().model_copy(update={"branch_stats": None})
    await RecordsManager._on_credit_phase_cancelled(manager, record)
    results = (await asyncio.wait_for(processing, timeout=1)).results

    assert results.was_cancelled is True
    assert results.loop_run == CANCELLED_LOOP.loop_run
    assert results.measuring_start_s == 72.0
    assert results.run_stop is None
    accumulator.set_loop_slice_times.assert_called_once_with(CANCELLED_LOOP)
