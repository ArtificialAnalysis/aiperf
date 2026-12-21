# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import time
from unittest.mock import AsyncMock, MagicMock

import msgspec
import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import (
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
)
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.metrics.loop_scoring import window_throughput
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import TrajectorySource

HELD_START = LoopRules(
    burn_in_seconds=0,
    measure_after_first_replies=True,
    measure_wait_cap_seconds=1800,
    # These tests feed their failures all at once: the time a stop needs is tested with the watch.
    dead_server_stop=AGENTPERF_V2.loop.dead_server_stop.model_copy(
        update={"min_failing_seconds": 0}
    ),
    set_hours=(1,),
    longest_pass_seconds=4500,
)


def make_loop_source(
    lanes: int = 2,
    sessions: int = 4,
    turns: int = 4,
    loop_requests: int | None = None,
    rung_hours: float | None = None,
    *,
    rules: LoopRules = HELD_START,
) -> TrajectorySource:
    """Sessions laid end to end on one loop, one second per turn."""
    dataset = DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=[
            ConversationMetadata(
                conversation_id=f"session-{s}",
                turns=[
                    TurnMetadata(timestamp_ms=1000.0 * (s * turns + t), delay_ms=100)
                    for t in range(turns)
                ],
            )
            for s in range(sessions)
        ],
    )
    return TrajectorySource(
        dataset_metadata=dataset,
        dataset_sampler=SequentialSampler(
            [c.conversation_id for c in dataset.conversations]
        ),
        concurrency=lanes,
        random_seed=0,
        loop=rules.model_copy(update={"rung_hours": rung_hours}),
        loop_requests=loop_requests,
    )


def make_loop_strategy(
    lanes: int = 2,
    sessions: int = 4,
    turns: int = 4,
    *,
    rules: LoopRules = HELD_START,
    source: TrajectorySource | None = None,
) -> AgenticReplayStrategy:
    """A profiling strategy over that loop, or over ``source``."""
    source = source or make_loop_source(lanes, sessions, turns, rules=rules)
    config = MagicMock(
        phase=CreditPhase.PROFILING,
        concurrency=lanes,
        agentic_cache_warmup_duration_sec=None,
    )
    issuer = AsyncMock()
    issuer.replay_gate = MagicMock()
    issuer.set_turn_annotator = MagicMock()
    issuer.stop_issuing = MagicMock()
    issuer.signal_sending_complete = MagicMock()
    lifecycle = MagicMock(is_sending_complete=False)
    lifecycle.now_ns.side_effect = time.time_ns
    return AgenticReplayStrategy(
        config=config,
        conversation_source=source,
        scheduler=MagicMock(),
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=lifecycle,
        run=None,
    )


@pytest.mark.asyncio
async def test_end_if_not_settled_first_request_still_out_stops_run_with_reason() -> (
    None
):
    strategy = make_loop_strategy()
    strategy.first_requests_out.add(("first-request", 0))

    strategy._end_if_not_settled()

    # Sending has stopped before the event loop runs anything else.
    strategy.credit_issuer.stop_issuing.assert_called_once()
    strategy.credit_issuer.signal_sending_complete.assert_called_once()
    strategy.lifecycle.finish_loop.assert_called_once()
    await strategy._stop_task
    strategy.credit_issuer.cancel_in_flight.assert_awaited_once()
    assert strategy.loop_slice_times().run_stop.reason == "first_reply_cap"


@pytest.mark.asyncio
async def test_end_if_not_settled_every_first_reply_back_keeps_running() -> None:
    strategy = make_loop_strategy()

    strategy._end_if_not_settled()

    strategy.credit_issuer.stop_issuing.assert_not_called()
    assert strategy.run_stop is None


@pytest.mark.asyncio
async def test_stop_run_second_stop_keeps_first_reason() -> None:
    strategy = make_loop_strategy()

    strategy.stop_run("first_reply_cap", "First replies were not back in time.")
    strategy.stop_run("another_reason", "A later stop.")
    await strategy._stop_task

    strategy.credit_issuer.cancel_in_flight.assert_awaited_once()
    assert strategy.loop_slice_times().run_stop.reason == "first_reply_cap"


@pytest.mark.asyncio
async def test_observe_credit_return_first_request_cancelled_by_stop_is_not_retried() -> (
    None
):
    strategy = make_loop_strategy()
    strategy.first_requests_out.add(("first-request", 0))
    strategy.stop_run("first_reply_cap", "First replies were not back in time.")
    await strategy._stop_task
    cancelled = Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="session-0",
        x_correlation_id="first-request",
        turn_index=0,
        num_turns=4,
        issued_at_ns=0,
    )

    strategy.observe_credit_return(cancelled, failed=True)

    assert not strategy.lanes_retrying_first_request


def first_request_strategy() -> tuple[AgenticReplayStrategy, Credit]:
    """A strategy that stops at a refusal for length, in its held start with one first request out, and that
    request."""
    strategy = make_loop_strategy(rules=STOPS_ON_LENGTH_REFUSAL)
    strategy.dispatching_first_requests = False
    strategy.phase_started_at = time.monotonic()
    strategy.first_requests_out.add(("first-request", 0))
    first = msgspec.structs.replace(
        make_return(turn_index=0), x_correlation_id="first-request"
    )
    strategy._correlation_to_lane["first-request"] = 0
    return strategy, first


@pytest.mark.asyncio
async def test_observe_credit_return_first_request_refused_for_length_stops_run_and_is_not_retried() -> (
    None
):
    strategy, first = first_request_strategy()

    strategy.observe_credit_return(first, failed=True, error=LENGTH_REFUSAL)
    await strategy._stop_task

    assert strategy.run_stop.reason == "context_overflow"
    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release.assert_not_called()
    assert strategy.measuring_started_at is None


def test_observe_credit_return_first_request_that_failed_otherwise_is_retried() -> None:
    strategy, first = first_request_strategy()

    strategy.observe_credit_return(first, failed=True, error="500: out of memory")

    assert strategy.lanes_retrying_first_request == {0}
    assert strategy.measuring_started_at is None


@pytest.mark.asyncio
async def test_observe_credit_return_measured_request_cancelled_by_stop_finishes_no_slice() -> (
    None
):
    strategy = make_loop_strategy()
    strategy.lanes_scheduled_past.add(0)
    strategy.measured_in_flight[0] = 1
    strategy.stop_run("first_reply_cap", "First replies were not back in time.")
    await strategy._stop_task
    cancelled = Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="session-0",
        x_correlation_id="last-measured-request",
        turn_index=1,
        num_turns=4,
        issued_at_ns=0,
        slice_lane=0,
    )

    strategy.observe_credit_return(cancelled, failed=True)

    assert 0 in strategy._lanes_in_slice


LENGTH_REFUSAL = "This model's maximum context length is 262144 tokens"
STOPS_ON_LENGTH_REFUSAL = HELD_START.model_copy(update={"stop_on_length_refusal": True})


@pytest.mark.asyncio
async def test_observe_credit_return_length_refusal_stops_run_as_context_overflow() -> (
    None
):
    strategy = make_loop_strategy(rules=STOPS_ON_LENGTH_REFUSAL)
    refused = msgspec.structs.replace(make_return(), lane=1)

    strategy.observe_credit_return(refused, failed=True, error=LENGTH_REFUSAL)

    # Sending has stopped before the event loop runs anything else.
    strategy.credit_issuer.stop_issuing.assert_called_once()
    await strategy._stop_task
    strategy.credit_issuer.cancel_in_flight.assert_awaited_once()
    run_stop = strategy.loop_slice_times().run_stop
    assert run_stop.reason == "context_overflow"
    assert "lane 1" in run_stop.detail
    assert LENGTH_REFUSAL in run_stop.detail


def test_observe_credit_return_length_refusal_stops_nothing_where_the_rules_do_not_ask() -> (
    None
):
    strategy = make_loop_strategy()

    strategy.observe_credit_return(make_return(), failed=True, error=LENGTH_REFUSAL)

    assert strategy.run_stop is None
    strategy.credit_issuer.stop_issuing.assert_not_called()


def test_observe_credit_return_length_refusal_cut_off_by_the_client_stops_nothing() -> (
    None
):
    strategy = make_loop_strategy(rules=STOPS_ON_LENGTH_REFUSAL)

    strategy.observe_credit_return(
        make_return(), failed=True, cancelled=True, error=LENGTH_REFUSAL
    )

    assert strategy.run_stop is None


def make_return(turn_index: int = 1) -> Credit:
    return Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="session-0",
        x_correlation_id="some-request",
        turn_index=turn_index,
        num_turns=4,
        issued_at_ns=0,
    )


@pytest.mark.asyncio
async def test_observe_credit_return_every_request_failing_stops_run_as_dead_server() -> (
    None
):
    strategy = make_loop_strategy()

    # One more than either rule needs at two lanes; returns after the stop are not counted.
    for _ in range(21):
        strategy.observe_credit_return(make_return(), failed=True)
    await strategy._stop_task

    strategy.credit_issuer.cancel_in_flight.assert_awaited_once()
    assert strategy.loop_slice_times().run_stop.reason == "dead_server"


@pytest.mark.asyncio
async def test_observe_credit_return_stop_says_what_the_server_last_answered() -> None:
    strategy = make_loop_strategy()

    for _ in range(100):
        strategy.observe_credit_return(
            make_return(), failed=True, error="400: top_k must be 0 or more"
        )

    assert "The last error: 400: top_k must be 0 or more" in strategy.run_stop.detail
    assert "taken to be dead" not in strategy.run_stop.detail


@pytest.mark.asyncio
async def test_observe_credit_return_failures_after_measuring_ended_stop_nothing() -> (
    None
):
    # The hour was measured in full; what was in flight then fails as the server goes away.
    strategy = make_loop_strategy()
    strategy.measuring_started_wall_ns = 1_000
    strategy._end_measuring("time")

    for _ in range(100):
        strategy.observe_credit_return(make_return(), failed=True)

    assert strategy.run_stop is None
    strategy.credit_issuer.stop_issuing.assert_not_called()


@pytest.mark.asyncio
async def test_observe_credit_return_requests_cut_off_by_client_are_not_counted() -> (
    None
):
    strategy = make_loop_strategy()

    for _ in range(100):
        strategy.observe_credit_return(make_return(), failed=True, cancelled=True)

    strategy.credit_issuer.stop_issuing.assert_not_called()
    assert strategy.run_stop is None


@pytest.mark.asyncio
async def test_observe_credit_return_credit_that_sent_no_request_is_not_counted() -> (
    None
):
    strategy = make_loop_strategy()
    never_sent = Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="session-0",
        x_correlation_id="some-request",
        turn_index=1,
        num_turns=4,
        issued_at_ns=0,
        no_request=True,
    )

    for _ in range(10):
        strategy.observe_credit_return(make_return(), failed=True)
    strategy.observe_credit_return(never_sent, failed=False)

    assert strategy._dead_server_watch.in_a_row == 10
    assert len(strategy._dead_server_watch.span) == 10


async def test_mark_outside_slice_stamps_sending_lane_on_measured_and_overrun_turns() -> (
    None
):
    # Two lanes share 16 one-second turns, so lane 0's slice is the first 8.
    strategy = make_loop_strategy(lanes=2)
    strategy.dispatching_first_requests = False
    strategy._correlation_to_lane["lane-0-request"] = 0

    def turn(conversation_id: str) -> TurnToSend:
        return TurnToSend(
            conversation_id=conversation_id,
            x_correlation_id="lane-0-request",
            turn_index=1,
            num_turns=4,
        )

    in_slice = strategy._mark_outside_slice(turn("session-0"))
    overrun = strategy._mark_outside_slice(turn("session-2"))

    assert (in_slice.lane, in_slice.slice_lane, in_slice.outside_slice) == (0, 0, False)
    assert (overrun.lane, overrun.slice_lane, overrun.outside_slice) == (0, None, True)


def test_loop_source_request_count_that_matches_the_rung_is_accepted() -> None:
    # Four sessions of four turns are 16 requests.
    assert make_loop_source(sessions=4, turns=4, loop_requests=16).is_loop


def test_loop_source_request_count_that_differs_from_the_rung_is_refused() -> None:
    with pytest.raises(ValueError, match="holds 16 requests"):
        make_loop_source(sessions=4, turns=4, loop_requests=20)


def test_loop_source_rung_is_chosen_even_when_the_whole_file_fits_one_pass() -> None:
    # Four 4-second sessions. The rung is the first three; at 8 lanes one lane's share is under 2 s either way.
    source = make_loop_source(lanes=8, sessions=4, turns=4, rung_hours=11 / 3600)

    assert len(source._loop_roots) == 3


def test_loop_slice_times_measuring_never_started_has_no_window() -> None:
    loop_run = make_loop_strategy(lanes=2).loop_slice_times().loop_run

    assert loop_run.lanes == 2
    assert loop_run.window is None


def test_loop_slice_times_every_slice_finished_ends_the_window_by_slices() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    window = strategy.loop_slice_times().loop_run.window
    assert window.ended_by == "slices"
    assert window.start_ns == 1_000 < window.end_ns


@pytest.mark.asyncio
async def test_loop_slice_times_stopped_run_ends_the_window_by_stop() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.stop_run("dead_server", "The server stopped answering.")
    await strategy._stop_task
    # Lanes that retire afterwards do not move the end.
    strategy.lanes_scheduled_past.update({0, 1})
    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.loop_slice_times().loop_run.window.ended_by == "stop"


@pytest.mark.asyncio
async def test_loop_slice_times_run_limit_ends_the_window_when_sending_stopped() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 5_000
    # While requests in flight finish, the last lanes retire and the server dies: neither moves the end.
    strategy.lanes_scheduled_past.update({0, 1})
    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)
    strategy.stop_run("dead_server", "The server stopped answering.")
    await strategy._stop_task

    times = strategy.loop_slice_times()
    assert (times.loop_run.window.end_ns, times.loop_run.window.ended_by) == (
        5_000,
        "run_limit",
    )
    # The stop that came first in the code keeps its reason.
    assert times.run_stop.reason == "dead_server"


@pytest.mark.asyncio
async def test_loop_slice_times_measuring_time_passing_ends_the_window_by_time() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy.conversation_source._loop = HELD_START.model_copy(
        update={"measure_for_seconds": 3600.0}
    )
    strategy.measuring_started_wall_ns = 1_000

    strategy._stop_measuring()

    window = strategy.loop_slice_times().loop_run.window
    assert window.ended_by == "time"
    assert (window.start_ns, window.end_ns) == strategy.measured_window_ns


def test_measuring_first_replies_back_after_sending_stopped_starts_no_measuring() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy.phase_started_at = time.monotonic()
    strategy.dispatching_first_requests = False
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 5_000

    strategy._release_if_first_requests_back()

    assert strategy._measuring() is False
    assert strategy.loop_slice_times().loop_run.window is None


def test_loop_slice_times_read_before_sending_is_over_ends_nothing() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000

    early = strategy.loop_slice_times()

    assert early.run_stop is None
    assert early.loop_run.window is None
    # Measuring goes on: the run then finishes every slice, and is not marked as cut short.
    strategy.lanes_scheduled_past.update({0, 1})
    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)
    strategy.lifecycle.is_sending_complete = True
    at_the_end = strategy.loop_slice_times()
    assert at_the_end.loop_run.window.ended_by == "slices"
    assert at_the_end.run_stop is None


def test_idle_skip_made_as_measuring_ends_is_outside_the_window_on_a_clock_that_has_not_ticked() -> (
    None
):
    strategy = make_loop_strategy(lanes=1)
    strategy.lifecycle.now_ns.side_effect = None
    strategy.lifecycle.now_ns.return_value = 1_200_000_000_000
    strategy._system_idle_gap_cap_seconds = 0.0
    strategy.scheduler.running_count = 0
    strategy.scheduler.cap_pending_delay.return_value = 60.0
    strategy.measuring_started_wall_ns = 1_000
    # The last measured reply returns: its lane retires, which ends measuring, and with nothing in flight the
    # next pause is skipped, in the same instant.
    strategy.lanes_scheduled_past.add(0)
    strategy.finish_lane_if_done(0)
    strategy.enforce_system_idle_cap(0)

    loop_run = strategy.loop_slice_times().loop_run

    assert loop_run.idle_skips[0][0] > loop_run.window.end_ns
    assert window_throughput([], loop_run).idle_skipped_s == 0


def idle_strategy(pause_after_failure_seconds: float = 1.0) -> AgenticReplayStrategy:
    rules = HELD_START.model_copy(
        update={"pause_after_failure_seconds": pause_after_failure_seconds}
    )
    strategy = make_loop_strategy(rules=rules)
    strategy._system_idle_gap_cap_seconds = 0.0
    strategy.scheduler.running_count = 0
    strategy.scheduler.cap_pending_delay.return_value = 0.0
    return strategy


def test_idle_skip_straight_after_a_failed_request_leaves_the_loops_pause() -> None:
    """With no pause left, a server that refuses every request is sent the rest of the loop at once."""
    strategy = idle_strategy()

    strategy.note_failed_request(make_return(), cancelled=False)
    strategy.enforce_system_idle_cap(0)

    (left,), _ = strategy.scheduler.cap_pending_delay.call_args
    assert left == pytest.approx(1.0, abs=0.1)


def test_idle_skip_leaves_the_pause_after_a_failure_though_another_request_then_succeeded() -> (
    None
):
    """One user's reply must not take away the pause another user's failed request began."""
    strategy = idle_strategy()
    strategy.note_failed_request(make_return(), cancelled=False)

    strategy.observe_credit_return(make_return(), failed=False)
    strategy.enforce_system_idle_cap(0)

    (left,), _ = strategy.scheduler.cap_pending_delay.call_args
    assert left == pytest.approx(1.0, abs=0.1)


def test_idle_skip_leaves_no_pause_once_the_pause_after_a_failure_is_over() -> None:
    strategy = idle_strategy()
    strategy.note_failed_request(make_return(), cancelled=False)
    strategy._last_failure_at -= 2.0

    strategy.enforce_system_idle_cap(0)

    strategy.scheduler.cap_pending_delay.assert_called_once_with(0.0)


def test_idle_skip_after_a_request_the_client_cut_off_leaves_no_pause() -> None:
    strategy = idle_strategy()

    strategy.note_failed_request(make_return(), cancelled=True)
    strategy.enforce_system_idle_cap(0)

    strategy.scheduler.cap_pending_delay.assert_called_once_with(0.0)


def failing_lane_strategy() -> tuple[AgenticReplayStrategy, Credit]:
    """A strategy and a request of lane 0, which has just failed."""
    strategy = idle_strategy()
    credit = msgspec.structs.replace(make_return(), lane=0)
    strategy._correlation_to_lane[credit.x_correlation_id] = 0
    strategy.note_failed_request(credit, cancelled=False)
    return strategy, credit


@pytest.mark.asyncio
async def test_dispatch_next_turn_of_a_lane_whose_request_failed_waits_the_loops_pause() -> (
    None
):
    strategy, credit = failing_lane_strategy()

    await strategy._dispatch_next_turn(credit)

    (delay_s, _), _ = strategy.scheduler.schedule_later.call_args
    # The recorded pause is 0.1 s: the lane waits the loop's second.
    assert delay_s == pytest.approx(1.0, abs=0.1)


@pytest.mark.asyncio
async def test_dispatch_next_turn_of_another_lane_keeps_its_recorded_pause() -> None:
    strategy, _ = failing_lane_strategy()
    other = msgspec.structs.replace(make_return(), x_correlation_id="lane-1-request")
    strategy._correlation_to_lane[other.x_correlation_id] = 1

    await strategy._dispatch_next_turn(other)

    (delay_s, _), _ = strategy.scheduler.schedule_later.call_args
    assert delay_s == pytest.approx(0.1)


def test_note_failed_request_of_a_subagent_whose_tree_is_already_gone_still_starts_its_lanes_pause() -> (
    None
):
    """A subagent's last turn can end the tree before its return is observed: the credit names the lane."""
    strategy = idle_strategy()
    orphan = msgspec.structs.replace(
        make_return(), x_correlation_id="child-of-a-drained-tree", lane=1, agent_depth=1
    )

    strategy.note_failed_request(orphan, cancelled=False)

    assert strategy._pause_left(1) == pytest.approx(1.0, abs=0.1)
    assert strategy._pause_left(0) == 0.0


def test_on_tree_drained_after_a_failed_last_turn_starts_the_next_session_after_the_pause() -> (
    None
):
    """A lane whose session ended on a failed request must not start the next one at once."""
    strategy, credit = failing_lane_strategy()
    strategy._root_to_lane[credit.x_correlation_id] = 0

    strategy._on_tree_drained(credit.x_correlation_id, CreditPhase.PROFILING)

    (delay_s, _), _ = strategy.scheduler.schedule_later.call_args
    assert delay_s == pytest.approx(1.0, abs=0.1)


def test_loop_slice_times_carries_the_idle_skips() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy._idle_skips.append((5_000, 12.5))

    assert strategy.loop_slice_times().loop_run.idle_skips == [(5_000, 12.5)]
