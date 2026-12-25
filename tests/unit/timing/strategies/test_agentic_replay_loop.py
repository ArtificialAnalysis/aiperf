# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import msgspec
import pytest

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import (
    ConversationBranchMode,
    CreditPhase,
    PrerequisiteKind,
)
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.messages import FirstToken
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.metrics.loop_scoring import RequestRow, window_throughput
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import TrajectorySource

HELD_START = LoopRules(
    burn_in_seconds=0,
    measure_after_first_replies=True,
    measure_wait_cap_seconds=1800,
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
        finite_replay=False,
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

    strategy.observe_credit_return(cancelled, cancelled=True)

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

    strategy.observe_credit_return(first, error=LENGTH_REFUSAL)
    await strategy._stop_task

    assert strategy.run_stop.reason == "context_overflow"
    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release.assert_not_called()
    assert strategy.measuring_started_at is None


def test_observe_credit_return_first_request_that_failed_otherwise_is_retried() -> None:
    strategy, first = first_request_strategy()

    strategy.observe_credit_return(first, error="500: out of memory")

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

    strategy.observe_credit_return(cancelled, cancelled=True)

    assert 0 in strategy._lanes_in_slice


LENGTH_REFUSAL = "This model's maximum context length is 262144 tokens"
STOPS_ON_LENGTH_REFUSAL = HELD_START.model_copy(update={"stop_on_length_refusal": True})


@pytest.mark.asyncio
async def test_observe_credit_return_length_refusal_stops_run_as_context_overflow() -> (
    None
):
    strategy = make_loop_strategy(rules=STOPS_ON_LENGTH_REFUSAL)
    refused = msgspec.structs.replace(make_return(), lane=1)

    strategy.observe_credit_return(refused, error=LENGTH_REFUSAL)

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

    strategy.observe_credit_return(make_return(), error=LENGTH_REFUSAL)

    assert strategy.run_stop is None
    strategy.credit_issuer.stop_issuing.assert_not_called()


def test_observe_credit_return_length_refusal_cut_off_by_the_client_stops_nothing() -> (
    None
):
    strategy = make_loop_strategy(rules=STOPS_ON_LENGTH_REFUSAL)

    strategy.observe_credit_return(make_return(), cancelled=True, error=LENGTH_REFUSAL)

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
    strategy.stop_run("context_overflow", "The server refused a prompt as too long.")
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
    # While requests in flight finish, the last lanes retire and the run is stopped: neither moves the end.
    strategy.lanes_scheduled_past.update({0, 1})
    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)
    strategy.stop_run("context_overflow", "The server refused a prompt as too long.")
    await strategy._stop_task

    times = strategy.loop_slice_times()
    assert (times.loop_run.window.end_ns, times.loop_run.window.ended_by) == (
        5_000,
        "run_limit",
    )
    # The stop that came first in the code keeps its reason.
    assert times.run_stop.reason == "context_overflow"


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


TIMED = HELD_START.model_copy(
    update={
        "measure_for_seconds": 2700.0,
        "measure_for_from_users": 2,
        "settle_seconds": 0.02,
    }
)


def strategy_with_first_replies_back(
    lanes: int = 2, rules: LoopRules = TIMED
) -> AgenticReplayStrategy:
    strategy = make_loop_strategy(lanes=lanes, rules=rules)
    strategy.credit_issuer.replay_gate.release.return_value = []
    strategy.phase_started_at = time.monotonic()
    strategy.dispatching_first_requests = False
    for lane in range(lanes):
        strategy._correlation_to_lane[f"lane-{lane}"] = lane
    strategy._release_if_first_requests_back()
    return strategy


def turn_of(lane: int, session: int, turn_index: int) -> TurnToSend:
    return TurnToSend(
        conversation_id=f"session-{session}",
        x_correlation_id=f"lane-{lane}",
        turn_index=turn_index,
        num_turns=4,
    )


@pytest.mark.asyncio
async def test_timed_run_measures_every_request_once_the_server_has_settled() -> None:
    strategy = strategy_with_first_replies_back()

    settling = strategy._mark_outside_slice(turn_of(lane=0, session=0, turn_index=1))
    # No turn goes out as the wait ends: measuring starts all the same.
    await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.05)
    started = strategy.measuring_started_at is not None
    in_its_slice = strategy._mark_outside_slice(
        turn_of(lane=0, session=0, turn_index=2)
    )
    in_the_other_lanes = strategy._mark_outside_slice(
        turn_of(lane=0, session=3, turn_index=0)
    )

    assert settling.outside_slice and settling.slice_lane is None
    assert started
    assert [
        (t.outside_slice, t.slice_lane) for t in (in_its_slice, in_the_other_lanes)
    ] == [(False, 0)] * 2
    strategy._stop_measuring()
    run = strategy.loop_slice_times().loop_run
    settled_s = (run.window.start_ns - run.first_replies_ns) / NANOS_PER_SECOND
    assert settled_s == pytest.approx(0.02, abs=0.015)


def strategy_with_first_requests_out(
    rules: LoopRules = TIMED,
) -> AgenticReplayStrategy:
    """Two lanes, whose first requests have gone out and are not answered yet, in a run that settles from the first
    tokens."""
    strategy = make_loop_strategy(
        rules=rules.model_copy(update={"settle_from_first_tokens": True})
    )
    strategy.credit_issuer.replay_gate.release.return_value = []
    strategy.phase_started_at = time.monotonic()
    for lane in (0, 1):
        strategy._correlation_to_lane[f"lane-{lane}"] = lane
        assert strategy._sent_at_start(first_turn_of(lane))
    strategy.dispatching_first_requests = False
    return strategy


def first_turn_of(lane: int) -> TurnToSend:
    return msgspec.structs.replace(
        turn_of(lane=lane, session=lane, turn_index=1), is_session_start=True
    )


def first_token_of(lane: int, turn_index: int = 1) -> FirstToken:
    return FirstToken(
        credit_id=lane,
        phase=CreditPhase.PROFILING,
        ttft_ns=1,
        x_correlation_id=f"lane-{lane}",
        turn_index=turn_index,
    )


def return_of(lane: int, turn_index: int = 1) -> Credit:
    return msgspec.structs.replace(
        make_return(turn_index), x_correlation_id=f"lane-{lane}"
    )


def waits_for_first_requests(strategy: AgenticReplayStrategy) -> bool:
    return strategy.first_replies_wall_ns is None


@pytest.mark.asyncio
async def test_timed_run_settles_from_every_lanes_first_token_while_the_replies_go_on() -> (
    None
):
    strategy = strategy_with_first_requests_out()

    # Lane 0's reply is short. Its next turn stays held until lane 1 has a first token.
    await strategy.handle_first_token(first_token_of(lane=0))
    strategy.observe_credit_return(return_of(lane=0))
    assert waits_for_first_requests(strategy)
    strategy.credit_issuer.replay_gate.release.assert_not_called()

    await strategy.handle_first_token(first_token_of(lane=1))
    strategy.credit_issuer.replay_gate.release.assert_called_once()
    assert strategy.measuring_started_at is None
    await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.05)
    assert strategy.measuring_started_at is not None

    # Lane 1's long reply ends at last, which starts nothing again.
    strategy.observe_credit_return(return_of(lane=1))
    strategy.credit_issuer.replay_gate.release.assert_called_once()
    strategy._stop_measuring()
    run = strategy.loop_slice_times().loop_run
    settled_s = (run.window.start_ns - run.first_replies_ns) / NANOS_PER_SECOND
    assert settled_s == pytest.approx(0.02, abs=0.015)


@pytest.mark.asyncio
async def test_first_request_that_fails_after_its_first_token_is_replaced_while_others_wait() -> (
    None
):
    strategy = strategy_with_first_requests_out()
    await strategy.handle_first_token(first_token_of(lane=0))

    strategy.observe_credit_return(return_of(lane=0), error="connection lost")
    await strategy.handle_first_token(first_token_of(lane=1))
    assert strategy.lanes_retrying_first_request == {0}
    assert waits_for_first_requests(strategy)

    assert strategy._sent_at_start(turn_of(lane=0, session=0, turn_index=2))
    # A late word of the failed request is not the new one's first token.
    await strategy.handle_first_token(first_token_of(lane=0))
    assert waits_for_first_requests(strategy)
    await strategy.handle_first_token(first_token_of(lane=0, turn_index=2))
    assert not waits_for_first_requests(strategy)


@pytest.mark.asyncio
async def test_first_reply_that_fails_once_the_wait_is_over_holds_nothing_up() -> None:
    strategy = strategy_with_first_requests_out()
    for lane in (0, 1):
        await strategy.handle_first_token(first_token_of(lane))

    strategy.observe_credit_return(return_of(lane=0), error="connection lost")

    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release.assert_called_once()


@pytest.mark.asyncio
async def test_first_reply_that_ends_without_word_of_a_first_token_still_counts() -> (
    None
):
    strategy = strategy_with_first_requests_out()

    for lane in (0, 1):
        strategy.observe_credit_return(return_of(lane))

    assert not waits_for_first_requests(strategy)


@pytest.mark.asyncio
async def test_wait_cap_stops_only_a_run_in_which_a_first_token_is_missing() -> None:
    stuck, answered = (strategy_with_first_requests_out() for _ in range(2))
    await stuck.handle_first_token(first_token_of(lane=0))
    for lane in (0, 1):
        await answered.handle_first_token(first_token_of(lane))

    for strategy in (stuck, answered):
        strategy._end_if_not_settled()

    assert answered.run_stop is None
    assert stuck.run_stop.reason == "first_reply_cap"
    assert "1 first requests without a first token" in stuck.run_stop.detail
    # The missing one comes too late to start anything.
    await stuck.handle_first_token(first_token_of(lane=1))
    stuck.credit_issuer.replay_gate.release.assert_not_called()


@pytest.mark.asyncio
async def test_run_stopped_while_first_requests_go_out_does_not_start_to_settle() -> (
    None
):
    strategy = strategy_with_first_requests_out()
    strategy.dispatching_first_requests = True
    for lane in (0, 1):
        await strategy.handle_first_token(first_token_of(lane))
    strategy.stop_run("context_overflow", "The server refused a prompt as too long.")

    strategy.dispatching_first_requests = False
    strategy._release_if_first_requests_back()

    assert waits_for_first_requests(strategy)
    strategy.credit_issuer.replay_gate.release.assert_not_called()


@pytest.mark.asyncio
async def test_run_too_small_for_a_measuring_time_waits_for_the_end_of_every_first_reply() -> (
    None
):
    strategy = strategy_with_first_requests_out(
        rules=TIMED.model_copy(update={"measure_for_from_users": 3})
    )

    for lane in (0, 1):
        await strategy.handle_first_token(first_token_of(lane))
    assert waits_for_first_requests(strategy)

    for lane in (0, 1):
        strategy.observe_credit_return(return_of(lane))
    assert not waits_for_first_requests(strategy)


@pytest.mark.parametrize(("measure_for_from_users", "reports"), [(2, True), (3, False)])
@pytest.mark.asyncio
async def test_only_the_first_requests_of_a_timed_run_report_their_first_token(
    measure_for_from_users: int, reports: bool
) -> None:
    strategy = strategy_with_first_requests_out(
        rules=TIMED.model_copy(
            update={"measure_for_from_users": measure_for_from_users}
        )
    )

    first = strategy._mark_outside_slice(first_turn_of(lane=0))
    later = strategy._mark_outside_slice(turn_of(lane=0, session=0, turn_index=2))

    assert first.reports_first_token is reports
    assert later.reports_first_token is False


@pytest.mark.asyncio
async def test_timed_run_goes_on_when_every_lane_has_passed_its_slice() -> None:
    strategy = strategy_with_first_replies_back(
        rules=TIMED.model_copy(update={"settle_seconds": 0})
    )

    source = strategy.conversation_source
    # Lane 1 goes round the end of the loop, back to its first session.
    source.next_loop_root(1)
    source.next_loop_root(1)
    for lane, session in ((0, 2), (1, 0)):
        turn = turn_of(lane=lane, session=session, turn_index=0)
        assert source.past_slice(
            lane, source.turn_timestamp_ms(turn.conversation_id, 0)
        )
        strategy.note_scheduled_turn(turn)
    assert strategy.measuring_ended is None

    strategy._stop_measuring()

    times = strategy.loop_slice_times()
    assert times.loop_run.window.ended_by == "time"
    assert times.window_lanes == [0, 1]


@pytest.mark.asyncio
async def test_run_too_small_for_a_measuring_time_measures_slices_at_once() -> None:
    strategy = strategy_with_first_replies_back(
        rules=TIMED.model_copy(update={"measure_for_from_users": 3})
    )

    inside = strategy._mark_outside_slice(turn_of(lane=0, session=0, turn_index=1))
    past_it = strategy._mark_outside_slice(turn_of(lane=0, session=3, turn_index=0))

    assert inside.slice_lane == 0
    assert past_it.outside_slice


@pytest.mark.asyncio
async def test_run_stopped_while_the_server_settles_never_measures() -> None:
    strategy = strategy_with_first_replies_back()
    strategy.stop_run("context_overflow", "The server refused a prompt as too long.")
    await strategy._stop_task

    await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.05)

    assert strategy.loop_slice_times().loop_run.window is None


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


def test_window_holds_the_requests_and_idle_skips_made_in_it_though_the_wall_clock_was_corrected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request times do not move when the machine's clock is corrected, so the window must not move either."""
    strategy = make_loop_strategy(lanes=1)
    strategy._system_idle_gap_cap_seconds = 0.0
    strategy.scheduler.running_count = 0
    strategy.scheduler.cap_pending_delay.return_value = 60.0
    strategy.phase_started_at = time.monotonic()
    strategy.dispatching_first_requests = False
    request_clock_ns = time.time_ns
    monkeypatch.setattr(
        time, "time_ns", lambda: request_clock_ns() + 10 * NANOS_PER_SECOND
    )

    assert strategy._measuring()
    sent_ns = request_clock_ns()
    strategy.enforce_system_idle_cap(0)
    request = RequestRow(
        lane=0,
        measured=True,
        start_ns=sent_ns,
        first_token_ns=sent_ns,
        end_ns=request_clock_ns(),
        output_tokens=100,
        failed=False,
    )
    strategy.lanes_scheduled_past.add(0)
    strategy.finish_lane_if_done(0)

    throughput = window_throughput([request], strategy.loop_slice_times().loop_run)
    assert throughput.output_tokens == 100
    assert throughput.idle_skipped_s == 60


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

    strategy.observe_credit_return(make_return())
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


@pytest.mark.asyncio
async def test_main_agent_waiting_at_the_start_resumes_as_soon_as_its_sub_agent_finishes() -> (
    None
):
    dataset = DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=[
            ConversationMetadata(
                conversation_id="main",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, branch_ids=["main:0"]),
                    TurnMetadata(
                        timestamp_ms=400_000.0,
                        delay_ms=0.0,
                        prerequisites=[
                            TurnPrerequisite(
                                kind=PrerequisiteKind.SPAWN_JOIN, branch_id="main:0"
                            )
                        ],
                    ),
                ],
                branches=[
                    ConversationBranchInfo(
                        branch_id="main:0",
                        child_conversation_ids=["sub"],
                        mode=ConversationBranchMode.SPAWN,
                    )
                ],
            ),
            ConversationMetadata(
                conversation_id="sub",
                is_root=False,
                turns=[
                    TurnMetadata(timestamp_ms=1_000.0),
                    TurnMetadata(timestamp_ms=300_000.0),
                ],
            ),
        ],
    )
    # The second of two lanes enters halfway round the loop, while the sub-agent is running.
    source = TrajectorySource(
        dataset_metadata=dataset,
        dataset_sampler=SequentialSampler(["main"]),
        concurrency=2,
        random_seed=0,
        loop=HELD_START,
    )
    strategy = make_loop_strategy(source=source)
    issuer = strategy.credit_issuer
    orchestrator = strategy.branch_orchestrator = BranchOrchestrator(
        conversation_source=source, credit_issuer=issuer, scheduler=MagicMock()
    )
    await strategy._dispatch_snapshot_for_profiling(
        source.trajectories[1], 1, strategy._profiling_phase_t0_offset_ms()
    )
    (sub_agent,) = orchestrator._child_to_join
    issuer.dispatch_join_turn.assert_not_awaited()

    await orchestrator.on_child_leaf_reached(sub_agent)

    issuer.dispatch_join_turn.assert_awaited_once()
