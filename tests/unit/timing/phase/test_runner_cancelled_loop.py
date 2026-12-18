# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the phase runner publishes of a phase that is cancelled while it runs."""

from unittest.mock import AsyncMock, MagicMock

from aiperf.timing.phase.runner import PhaseRunner
from tests.unit.timing.phase.test_runner import (
    cfg,
    make_runner,
    mock_callback,
    mock_cancel_policy,
    mock_conc_mgr,
)
from tests.unit.timing.phase.test_runner_stopped_loop import (
    runner_with_one_request_in_flight,
)


def runner_measuring_a_loop() -> PhaseRunner:
    """A started runner on a loop that began measuring, with one request in flight."""
    runner, strategy = runner_with_one_request_in_flight()
    runner._strategy = strategy
    strategy.measuring_started_wall_ns = 1_000
    return runner


async def test_publish_cancelled_sends_the_loop_record_with_measuring_ended_at_the_cancel() -> (
    None
):
    runner = runner_measuring_a_loop()

    runner.cancel()
    await runner.publish_cancelled()

    publish = runner._phase_publisher.publish_phase_complete
    publish.assert_awaited_once()
    stats = publish.await_args.args[0]
    sent = publish.await_args.kwargs
    # As the phase cancelled message, which does not say the phase is complete.
    assert sent["cancelled"] is True
    assert (stats.was_cancelled, stats.requests_sent) == (True, 1)
    window = sent["loop_slice_times"].loop_run.window
    assert (window.start_ns, window.ended_by) == (1_000, "cancel")
    assert sent["loop_slice_times"].run_stop is None


async def test_publish_cancelled_phase_off_the_loop_sends_its_counts_with_no_loop_record() -> (
    None
):
    runner = runner_measuring_a_loop()
    runner._strategy = MagicMock(spec=[])

    runner.cancel()
    await runner.publish_cancelled()

    sent = runner._phase_publisher.publish_phase_complete.await_args.kwargs
    assert sent["loop_slice_times"] is None


async def test_publish_cancelled_phase_that_had_not_started_sends_nothing() -> None:
    publisher = MagicMock(publish_phase_complete=AsyncMock())
    runner = make_runner(
        cfg(dur=7200.0, reqs=None, rate=None),
        MagicMock(),
        publisher,
        MagicMock(),
        mock_conc_mgr(),
        mock_cancel_policy(),
        mock_callback(),
    )

    runner.cancel()
    await runner.publish_cancelled()

    publisher.publish_phase_complete.assert_not_awaited()


async def test_publish_cancelled_message_that_cannot_be_sent_does_not_fail_the_cancel() -> (
    None
):
    runner = runner_measuring_a_loop()
    runner._phase_publisher.publish_phase_complete.side_effect = RuntimeError(
        "the message bus is down"
    )
    runner.warning = MagicMock()

    runner.cancel()
    await runner.publish_cancelled()

    assert "the message bus is down" in runner.warning.call_args.args[0]
