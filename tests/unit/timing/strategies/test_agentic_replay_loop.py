# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import msgspec
import pytest
from pytest import param

from aiperf.common.enums import ConversationBranchMode, CreditPhase, PrerequisiteKind
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.metrics.loop_scoring import window_throughput
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.conversation_source import SampledSession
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
async def test_observe_credit_return_failed_first_request_sends_that_lanes_queued_turns() -> (
    None
):
    """A subagent's turn queued while its lane's first request was still out. When that request fails, the lane's
    next root request may wait on the subagent, so the queued turn has to go out. Before, it stayed queued, and
    the start waited for the limit on first replies."""
    from aiperf.timing.replay_dependencies import ReplayIssueGate

    strategy = make_loop_strategy(lanes=2)
    gate = ReplayIssueGate(None)
    strategy.credit_issuer.replay_gate = gate
    strategy.scheduler.execute_async = lambda send: asyncio.ensure_future(send)
    strategy._root_to_lane = {"lane-0-root": 0, "lane-1-root": 1}
    strategy._correlation_to_lane = {}
    strategy.dispatching_first_requests = False
    strategy.first_requests_out.update({("lane-0-root", 0), ("lane-1-root", 0)})
    gate.hold(strategy._sent_at_start)
    sent: list[str] = []

    def turn_of(root: str, name: str) -> TurnToSend:
        return TurnToSend(
            conversation_id=name,
            x_correlation_id=name,
            turn_index=1,
            num_turns=4,
            agent_depth=1,
            parent_correlation_id=root,
            root_correlation_id=root,
        )

    def issue(name: str):
        async def send() -> bool:
            sent.append(name)
            return True

        return send

    await gate.submit(turn_of("lane-0-root", "lane-0-child"), issue("lane-0-child"))
    await gate.submit(turn_of("lane-1-root", "lane-1-child"), issue("lane-1-child"))
    assert sent == []
    failed_first = Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="session-0",
        x_correlation_id="lane-0-root",
        turn_index=0,
        num_turns=4,
        issued_at_ns=0,
    )

    strategy.observe_credit_return(failed_first, failed=True)
    await asyncio.sleep(0)

    assert sent == ["lane-0-child"]
    assert strategy.lanes_retrying_first_request == {0}
    # The other lane's turn is still queued, and goes out when the hold ends.
    for send in gate.release():
        await send()
    assert sent == ["lane-0-child", "lane-1-child"]


TOO_LONG = "This model's maximum context length is 262144 tokens."


@pytest.mark.parametrize(
    ("ends_session", "errors", "warnings"),
    [
        pytest.param(False, [TOO_LONG, TOO_LONG], 1, id="said-once-for-two-refusals"),
        pytest.param(False, ["Internal server error"], 0, id="another-failure-is-no-refusal"),
        pytest.param(True, [TOO_LONG], 0, id="a-scenario-that-allows-refusals-is-not-warned"),
    ],
)  # fmt: skip
def test_observe_credit_return_first_length_refusal_warns_that_the_run_is_invalid(
    ends_session: bool, errors: list[str], warnings: int
) -> None:
    rules = HELD_START.model_copy(update={"length_refusal_ends_session": ends_session})
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.warning = MagicMock()

    for turn_index, error in enumerate(errors, start=1):
        strategy.observe_credit_return(make_return(turn_index), failed=True, error=error)  # fmt: skip

    said = [c.args[0] for c in strategy.warning.call_args_list if "length_refusals" in c.args[0]]  # fmt: skip
    assert len(said) == warnings


def test_first_request_failed_for_no_lane_waits_for_nothing() -> None:
    # A request the strategy cannot place has no next request: nothing is waited for, and no turn is picked.
    strategy = make_loop_strategy()

    strategy._first_request_failed(None, None)

    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release_where.assert_not_called()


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


def test_observe_credit_return_measured_request_cut_off_as_the_run_is_cancelled_finishes_no_slice() -> (
    None
):
    """The last measured request, cancelled by an interrupt, must not end measuring as though its slice were done."""
    strategy = make_loop_strategy(lanes=1)
    strategy.dispatching_first_requests = False
    strategy.lanes_scheduled_past.add(0)
    strategy.measured_in_flight[0] = 1
    cut_off = msgspec.structs.replace(make_return(), slice_lane=0, lane=0)

    strategy.observe_credit_return(cut_off, failed=True, cancelled=True)

    assert strategy.measuring_ended is None
    assert strategy._lanes_in_slice == {0}


def first_request_strategy(
    *, sessions_go_on: bool
) -> tuple[AgenticReplayStrategy, Credit]:
    """A strategy in its held start with one first request out, and that request."""
    rules = HELD_START.model_copy(
        update={"length_refusal_ends_session": not sessions_go_on}
    )
    strategy = make_loop_strategy(rules=rules)
    strategy.dispatching_first_requests = False
    strategy.phase_started_at = time.monotonic()
    strategy.first_requests_out.add(("first-request", 0))
    first = msgspec.structs.replace(
        make_return(turn_index=0), x_correlation_id="first-request"
    )
    strategy._correlation_to_lane["first-request"] = 0
    return strategy, first


def test_observe_credit_return_first_request_refused_for_length_is_the_lanes_first_reply() -> (
    None
):
    """Its next turn would be refused too: sent in its place, a long session holds every other lane's start."""
    strategy, first = first_request_strategy(sessions_go_on=True)
    strategy.info = MagicMock()

    strategy.observe_credit_return(first, failed=True, error=LENGTH_REFUSAL)

    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release_where.assert_not_called()
    # It was the last first request out, so the held turns go out and measuring starts.
    strategy.credit_issuer.replay_gate.release.assert_called_once()
    assert strategy.measuring_started_at is not None
    # The line that opens measuring does not call a refusal a successful reply.
    opening = next(
        call.args[0]
        for call in strategy.info.call_args_list
        if "first reply" in call.args[0] and "every lane" in call.args[0]
    )
    assert (
        "every lane has had its first reply (1 of them a refusal for length)" in opening
    )


def test_observe_credit_return_first_request_refused_for_length_is_retried_where_the_session_ends() -> (
    None
):
    strategy, first = first_request_strategy(sessions_go_on=False)

    strategy.observe_credit_return(first, failed=True, error=LENGTH_REFUSAL)

    assert strategy.lanes_retrying_first_request == {0}


def test_observe_credit_return_first_request_that_failed_otherwise_is_retried() -> None:
    strategy, first = first_request_strategy(sessions_go_on=True)

    strategy.observe_credit_return(first, failed=True, error="500: out of memory")

    assert strategy.lanes_retrying_first_request == {0}
    assert strategy.measuring_started_at is None


def test_observe_credit_return_first_request_cut_off_by_the_client_is_not_called_failed() -> (
    None
):
    """A run cut during the held start cancels the first requests still out: none failed, none is sent again."""
    strategy = make_loop_strategy()
    strategy.first_requests_out.add(("first-request", 0))
    strategy.warning = MagicMock()
    cut_off = msgspec.structs.replace(
        make_return(turn_index=0), x_correlation_id="first-request"
    )

    strategy.observe_credit_return(cut_off, failed=True, cancelled=True)

    strategy.warning.assert_not_called()
    assert not strategy.lanes_retrying_first_request
    strategy.credit_issuer.replay_gate.release_where.assert_not_called()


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


@pytest.mark.parametrize("ends_session", [True, False])
def test_annotate_loop_turn_stamps_what_the_rules_say_a_length_refusal_does(
    ends_session: bool,
) -> None:
    rules = HELD_START.model_copy(update={"length_refusal_ends_session": ends_session})
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.dispatching_first_requests = False
    strategy._correlation_to_lane["lane-0-request"] = 0
    turn = TurnToSend(
        conversation_id="session-0",
        x_correlation_id="lane-0-request",
        turn_index=1,
        num_turns=4,
    )

    stamped = strategy._annotate_loop_turn(turn)

    assert stamped.length_refusal_ends_session is ends_session
    assert (stamped.lane, stamped.slice_lane, stamped.outside_slice) == (0, 0, False)


@pytest.mark.asyncio
async def test_handle_credit_return_length_refusal_sends_the_next_turn_when_the_session_goes_on() -> (
    None
):
    strategy = make_loop_strategy()
    strategy._dispatch_next_turn = AsyncMock()
    strategy._spawn_from_recycle_or_id = AsyncMock()
    refused = msgspec.structs.replace(make_return(), length_refusal_ends_session=False)

    await strategy.handle_credit_return(refused, error=LENGTH_REFUSAL)

    strategy._dispatch_next_turn.assert_awaited_once_with(refused)
    strategy._spawn_from_recycle_or_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_credit_return_length_refusal_ends_the_session_when_the_rules_say_so() -> (
    None
):
    strategy = make_loop_strategy()
    strategy._dispatch_next_turn = AsyncMock()
    strategy._spawn_from_recycle_or_id = AsyncMock()

    await strategy.handle_credit_return(make_return(), error=LENGTH_REFUSAL)

    strategy._dispatch_next_turn.assert_not_awaited()
    strategy._spawn_from_recycle_or_id.assert_awaited_once()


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
async def test_observe_credit_return_stop_leaves_a_key_out_of_the_servers_last_error() -> (
    None
):
    strategy = make_loop_strategy()
    echoed = "401: invalid key in header Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz012345"

    for _ in range(100):
        strategy.observe_credit_return(make_return(), failed=True, error=echoed)

    assert "401: invalid key" in strategy.run_stop.detail
    assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in strategy.run_stop.detail


@pytest.mark.asyncio
async def test_stop_run_cancel_that_fails_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = make_loop_strategy()
    strategy.credit_issuer.cancel_in_flight.side_effect = RuntimeError("router is gone")

    strategy.stop_run("dead_server", "The server stopped answering.")
    with pytest.raises(RuntimeError):
        await strategy._stop_task
    await asyncio.sleep(0)

    assert "could not cancel the requests in flight" in caplog.text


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


def test_finish_lane_if_done_every_slice_finished_keeps_sending_when_the_loop_measures_for_a_set_time() -> (
    None
):
    rules = HELD_START.model_copy(update={"measure_for_seconds": 3600.0})
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.phase_started_at = strategy.measuring_started_at = time.monotonic()
    strategy.measuring_started_wall_ns = 1_000
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.measuring_ended is None
    strategy.lifecycle.finish_loop.assert_not_called()
    strategy.credit_issuer.signal_sending_complete.assert_not_called()

    # The measuring time then ends the window, with no lane left in its slice.
    strategy._stop_measuring()

    assert strategy.loop_slice_times().loop_run.window.ended_by == "time"
    assert strategy.lanes_measured_to_stop == []
    strategy.credit_issuer.signal_sending_complete.assert_called_once()


def test_finish_lane_if_done_every_slice_finished_ends_a_run_too_small_for_the_measuring_time() -> (
    None
):
    rules = HELD_START.model_copy(
        update={"measure_for_seconds": 3600.0, "measure_for_from_users": 16}
    )
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.phase_started_at = strategy.measuring_started_at = time.monotonic()
    strategy.measuring_started_wall_ns = 1_000
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.loop_slice_times().loop_run.window.ended_by == "slices"
    strategy.credit_issuer.signal_sending_complete.assert_called_once()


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


def test_loop_slice_times_cancelled_run_ends_the_window_at_the_cancel_with_no_stop() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy.phase_started_at, strategy.measuring_started_at = 100.0, 172.0
    strategy.measuring_started_wall_ns = 1_000

    times = strategy.loop_slice_times(cancelled=True)

    window = times.loop_run.window
    assert window.ended_by == "cancel"
    assert window.start_ns == 1_000 < window.end_ns <= time.time_ns()
    assert times.measuring_start_s == 72.0
    assert times.loop_run.slice_turns == [8, 7]
    # A cancel is not a stop rule: the run is invalid as cancelled, with no stop's reason beside it.
    assert times.run_stop is None
    # The older rates take the window and the lanes still in their slices, not each lane's whole slice.
    assert times.measured_window_ns == (window.start_ns, window.end_ns)
    assert times.window_lanes == [0, 1]


def test_loop_slice_times_run_cancelled_before_measuring_started_has_no_window() -> (
    None
):
    times = make_loop_strategy(lanes=2).loop_slice_times(cancelled=True)

    assert times.loop_run.window is None
    assert times.measuring_start_s is None
    assert times.run_stop is None


@pytest.mark.asyncio
async def test_loop_slice_times_run_cancelled_after_a_stop_keeps_the_stop() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.stop_run("dead_server", "The server stopped answering.")
    await strategy._stop_task
    stopped_at = strategy.measuring_ended[0]

    times = strategy.loop_slice_times(cancelled=True)

    assert (times.loop_run.window.end_ns, times.loop_run.window.ended_by) == (
        stopped_at,
        "stop",
    )
    assert times.run_stop.reason == "dead_server"


def test_loop_slice_times_run_cancelled_after_its_limit_stopped_the_sending_is_ended_by_the_limit() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 5_000

    times = strategy.loop_slice_times(cancelled=True)

    assert (times.loop_run.window.end_ns, times.loop_run.window.ended_by) == (
        5_000,
        "run_limit",
    )
    assert times.run_stop.reason == "run_limit"


def with_first_replies_back(rules: LoopRules) -> AgenticReplayStrategy:
    """A two-lane strategy whose lanes have both had their first reply."""
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.phase_started_at = time.monotonic()
    strategy.dispatching_first_requests = False
    return strategy


@pytest.mark.asyncio
async def test_measuring_with_a_margin_starts_by_itself_when_the_margin_has_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timers: list[tuple[float, object]] = []
    monkeypatch.setattr(
        asyncio.get_running_loop(),
        "call_later",
        lambda delay, callback: timers.append((delay, callback)),
    )
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)

    assert strategy._measuring() is False
    first_replies_ns = strategy.loop_slice_times().loop_run.first_replies_ns
    assert strategy.measuring_started_wall_ns is None
    [(delay, end_margin)] = timers
    assert delay == 600.0

    # No turn goes out as the margin ends: its own timer starts the measuring.
    end_margin()

    assert strategy.measuring_started_wall_ns > first_replies_ns
    assert strategy._measuring() is True


@pytest.mark.asyncio
async def test_mark_outside_slice_slice_turn_sent_in_the_margin_is_not_measured() -> (
    None
):
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)
    strategy._correlation_to_lane["lane-0-request"] = 0
    turn = TurnToSend(
        conversation_id="session-0",
        x_correlation_id="lane-0-request",
        turn_index=1,
        num_turns=4,
    )

    sent = strategy._mark_outside_slice(turn)

    assert sent.slice_lane is None
    assert strategy.loop_slice_times().loop_run.slice_turns_before_measuring == [1, 0]


@pytest.mark.asyncio
async def test_finish_lane_if_done_every_slice_finished_in_the_margin_keeps_a_set_time_run_sending() -> (
    None
):
    # Ended there, a run on a fast server would stop before it had measured anything.
    rules = HELD_START.model_copy(
        update={"measure_for_seconds": 3600.0, "measure_margin_seconds": 600.0}
    )
    strategy = with_first_replies_back(rules)
    assert strategy._measuring() is False
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.measuring_ended is None
    strategy.lifecycle.finish_loop.assert_not_called()
    strategy.credit_issuer.signal_sending_complete.assert_not_called()


@pytest.mark.asyncio
async def test_finish_lane_if_done_every_slice_finished_in_the_margin_stops_a_run_that_measures_slices() -> (
    None
):
    # Such a run ends with its slices. With none measured it would write no result, so it is stopped with a reason.
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)
    assert strategy._measuring() is False
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.run_stop.reason == "nothing_measured"
    assert strategy.loop_slice_times().loop_run.window is None


@pytest.mark.asyncio
async def test_finish_lane_if_done_slices_all_sent_before_measuring_stop_a_run_that_measures_slices() -> (
    None
):
    # The last slice turn went out in the margin and came back after it: measuring had started, with nothing left
    # to measure. Ended by its slices, such a run would read as valid on a window of seconds.
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)
    assert strategy._measuring() is False
    strategy.early_slice_turns = 8
    strategy._end_margin()
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.run_stop.reason == "nothing_measured"


@pytest.mark.asyncio
async def test_finish_lane_if_done_every_slice_finished_before_the_first_replies_keeps_a_set_time_run_sending() -> (
    None
):
    rules = HELD_START.model_copy(update={"measure_for_seconds": 3600.0})
    strategy = make_loop_strategy(lanes=2, rules=rules)
    strategy.phase_started_at = time.monotonic()
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.measuring_ended is None
    strategy.lifecycle.finish_loop.assert_not_called()


def test_finish_lane_if_done_every_slice_finished_with_no_margin_ends_the_run_by_its_slices() -> (
    None
):
    # A loop with no margin has none to wait out: the run measured, and ends as it did before there was one.
    strategy = with_first_replies_back(HELD_START)
    assert strategy._measuring() is True
    strategy.lanes_scheduled_past.update({0, 1})

    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.run_stop is None
    assert strategy.loop_slice_times().loop_run.window.ended_by == "slices"


@pytest.mark.parametrize(
    ("needed", "told", "stopped"),
    [
        pytest.param(True, [True], True, id="missing"),
        pytest.param(True, [True, False], False, id="missing-then-seen"),
        pytest.param(True, [], False, id="nothing-was-said"),
        pytest.param(False, [True], False, id="missing-and-declared"),
    ],
)  # fmt: skip
@pytest.mark.asyncio
async def test_end_margin_server_that_reports_no_cached_tokens_stops_the_run(
    needed: bool, told: list[bool], stopped: bool
) -> None:
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)
    strategy._needs_cached_tokens = needed
    assert strategy._measuring() is False
    for missing in told:
        strategy.note_cached_tokens_missing(missing)

    strategy._end_margin()

    assert (strategy.run_stop is not None) is stopped
    assert (strategy.measuring_started_wall_ns is None) is stopped
    if stopped:
        assert strategy.run_stop.reason == "cached_tokens_not_reported"
        assert "--enable-cache-report" in strategy.run_stop.detail


@pytest.mark.asyncio
async def test_measuring_margin_that_ends_after_sending_stopped_starts_no_measuring() -> (
    None
):
    rules = HELD_START.model_copy(update={"measure_margin_seconds": 600.0})
    strategy = with_first_replies_back(rules)
    assert strategy._measuring() is False
    strategy.lifecycle.is_sending_complete = True
    # A run that is over is not stopped for what its server left out either.
    strategy._needs_cached_tokens = True
    strategy.note_cached_tokens_missing(True)

    strategy._end_margin()

    assert strategy.measuring_started_wall_ns is None
    assert strategy.run_stop is None


def test_measuring_first_replies_back_after_a_cancel_start_no_measuring() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.loop_slice_times(cancelled=True)
    strategy.dispatching_first_requests = False

    assert strategy._measuring() is False
    assert strategy.loop_slice_times().loop_run.window is None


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
    strategy.dispatching_first_requests = False
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 5_000

    strategy._release_if_first_requests_back()

    assert strategy._measuring() is False
    assert strategy.loop_slice_times().loop_run.window is None
    # The gate refused the held turns when sending stopped: releasing them here would send a subagent's.
    strategy.credit_issuer.replay_gate.release.assert_not_called()


def test_measuring_first_replies_back_as_a_run_limit_is_reached_starts_no_measuring() -> (
    None
):
    # The limit has been reached and the runner is about to stop the sending.
    strategy = make_loop_strategy(lanes=2)
    strategy.dispatching_first_requests = False
    strategy.stop_checker.can_send_any_turn.return_value = False

    strategy._release_if_first_requests_back()

    assert strategy.measuring_started_wall_ns is None
    strategy.credit_issuer.replay_gate.release.assert_not_called()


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


def test_idle_skip_made_once_sending_has_stopped_is_not_set_against_the_window() -> (
    None
):
    # A skip stamped then could share the instant the run limit ended the window, and count inside it.
    strategy = make_loop_strategy(lanes=1)
    strategy._system_idle_gap_cap_seconds = 0.0
    strategy.scheduler.running_count = 0
    strategy.scheduler.cap_pending_delay.return_value = 60.0
    strategy.lifecycle.is_sending_complete = True

    strategy.enforce_system_idle_cap(0)

    assert strategy._idle_skips == []
    # The pause is still pulled forward, as before, and counted: a turn that finishes what its parent began
    # may be waiting on it.
    strategy.scheduler.cap_pending_delay.assert_called_once()
    assert strategy._system_idle_seconds_skipped == 60.0


def test_idle_skip_made_while_sending_is_set_against_the_window() -> None:
    strategy = make_loop_strategy(lanes=1)
    strategy._system_idle_gap_cap_seconds = 0.0
    strategy.scheduler.running_count = 0
    strategy.scheduler.cap_pending_delay.return_value = 60.0
    strategy.lifecycle.is_sending_complete = False

    strategy.enforce_system_idle_cap(0)

    assert [seconds for _, seconds in strategy._idle_skips] == [60.0]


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


LENGTH_REFUSALS = ["This model's maximum context length is 262144 tokens"] * 40


def test_observe_credit_return_length_refusals_from_a_server_that_answers_stop_nothing() -> (
    None
):
    """One user in a long session past the server's context fails many requests in a row on a live server."""
    strategy = idle_strategy()
    strategy.observe_credit_return(make_return(), failed=False)

    for refusal in LENGTH_REFUSALS:
        strategy.observe_credit_return(make_return(), failed=True, error=refusal)

    assert strategy.run_stop is None
    assert strategy._dead_server_watch.in_a_row == 0


@pytest.mark.asyncio
async def test_observe_credit_return_length_refusals_from_a_server_that_never_answered_stop_the_run() -> (
    None
):
    """A server whose context is under every prompt has refused everything: the stop names its last error."""
    strategy = idle_strategy()

    for refusal in LENGTH_REFUSALS:
        strategy.observe_credit_return(make_return(), failed=True, error=refusal)

    assert strategy.run_stop.reason == "dead_server"
    assert "maximum context length" in strategy.run_stop.detail


def test_loop_slice_times_run_limit_before_measuring_started_is_a_stop() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 5_000

    times = strategy.loop_slice_times()

    assert times.loop_run.window is None
    assert times.run_stop.reason == "run_limit"
    assert "before measuring started" in times.run_stop.detail


def test_loop_slice_times_run_limit_while_measuring_is_a_stop() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000_000_000
    strategy.lifecycle.is_sending_complete = True
    strategy.lifecycle.sending_complete_at_ns = 21_000_000_000

    times = strategy.loop_slice_times()

    assert times.loop_run.window.ended_by == "run_limit"
    assert times.run_stop.reason == "run_limit"
    assert "20 s into measuring" in times.run_stop.detail


def test_loop_slice_times_run_that_measured_to_its_end_is_not_a_stop() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy.measuring_started_wall_ns = 1_000
    strategy.lanes_scheduled_past.update({0, 1})
    strategy.finish_lane_if_done(0)
    strategy.finish_lane_if_done(1)

    assert strategy.loop_slice_times().run_stop is None


@pytest.mark.parametrize(
    ("lanes", "slice_turns"),
    [
        # Sixteen turns; the last sits on the loop's seam, where no lane measures it.
        param(2, [8, 7], id="two-lanes"),
        param(16, [1] * 15 + [0], id="one-turn-a-lane"),
    ],
)  # fmt: skip
def test_loop_slice_turns_counts_the_loops_turns_in_each_lanes_slice(
    lanes: int, slice_turns: list[int]
) -> None:
    source = make_loop_source(lanes=lanes, sessions=4, turns=4)

    assert source.loop_slice_turns() == slice_turns


def test_loop_slice_turns_counts_the_turns_each_lane_measures() -> None:
    source = make_loop_source(lanes=4, sessions=4, turns=4)
    turns_ms = [1000.0 * turn for turn in range(16)]

    measured = [
        sum(source.in_slice(lane, turn_ms) for turn_ms in turns_ms) for lane in range(4)
    ]

    assert source.loop_slice_turns() == measured


def test_loop_slice_times_carries_each_lanes_slice_turns() -> None:
    loop_run = make_loop_strategy(lanes=2).loop_slice_times().loop_run

    assert loop_run.slice_turns == [8, 7]
    assert loop_run.slice_turns_before_measuring == [0, 0]


@pytest.mark.asyncio
async def test_mark_outside_slice_slice_turn_sent_before_measuring_is_counted_for_its_lane() -> (
    None
):
    strategy = make_loop_strategy(lanes=2)
    strategy._correlation_to_lane["lane-0-request"] = 0
    turn = TurnToSend(
        conversation_id="session-0",
        x_correlation_id="lane-0-request",
        turn_index=1,
        num_turns=4,
    )

    # First requests are still out, so measuring has not started.
    strategy._mark_outside_slice(turn)

    assert strategy.loop_slice_times().loop_run.slice_turns_before_measuring == [1, 0]


def test_loop_slice_times_carries_the_idle_skips() -> None:
    strategy = make_loop_strategy(lanes=2)
    strategy._idle_skips.append((5_000, 12.5))

    assert strategy.loop_slice_times().loop_run.idle_skips == [(5_000, 12.5)]


def session_with_subagent(
    name: str,
    turns_ms: list[float],
    subagent_ms: list[float],
    *,
    spawning_turn: int = 0,
) -> list[ConversationMetadata]:
    """A session and its one subagent. ``spawning_turn`` spawns the subagent and the turn after it waits for it.
    The recording puts the session's requests at ``turns_ms`` and the subagent's at ``subagent_ms``."""
    branch = f"{name}:{spawning_turn}"
    waits_for_subagent = TurnPrerequisite(
        kind=PrerequisiteKind.SPAWN_JOIN, branch_id=branch
    )
    return [
        ConversationMetadata(
            conversation_id=name,
            turns=[
                TurnMetadata(
                    timestamp_ms=ms,
                    delay_ms=100,
                    branch_ids=[branch] if turn == spawning_turn else [],
                    prerequisites=(
                        [waits_for_subagent] if turn == spawning_turn + 1 else []
                    ),
                )
                for turn, ms in enumerate(turns_ms)
            ],
            branches=[
                ConversationBranchInfo(
                    branch_id=branch,
                    child_conversation_ids=[f"{name}::subagent"],
                    mode=ConversationBranchMode.SPAWN,
                )
            ],
        ),
        ConversationMetadata(
            conversation_id=f"{name}::subagent",
            turns=[TurnMetadata(timestamp_ms=ms, delay_ms=100) for ms in subagent_ms],
            is_root=False,
        ),
    ]


async def send_first_requests(
    conversations: list[ConversationMetadata], lanes: int
) -> tuple[AgenticReplayStrategy, list[TurnToSend]]:
    """Put the sessions on one loop and send every lane's first request.

    Returns the strategy and the turns sent, in order, each stamped as the issuer stamps it. The list grows as the
    strategy and its branch orchestrator send more.
    """
    dataset = DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=conversations,
    )
    source = TrajectorySource(
        dataset_metadata=dataset,
        dataset_sampler=SequentialSampler(
            [c.conversation_id for c in conversations if c.is_root]
        ),
        concurrency=lanes,
        random_seed=0,
        loop=HELD_START,
    )
    strategy = make_loop_strategy(lanes, source=source)
    strategy.branch_orchestrator = BranchOrchestrator(source, strategy.credit_issuer)
    sent: list[TurnToSend] = []

    async def send(turn: TurnToSend) -> bool:
        sent.append(strategy._annotate_loop_turn(turn))
        return True

    async def send_first_turn(session: SampledSession) -> bool:
        return await send(session.build_first_turn())

    strategy.credit_issuer.issue_credit.side_effect = send
    strategy.credit_issuer.dispatch_first_turn.side_effect = send_first_turn
    # A turn the strategy schedules for later goes out as soon as the event loop runs.
    strategy.scheduler.schedule_later = lambda _, later: asyncio.ensure_future(later)
    await strategy._execute_profiling()
    await asyncio.sleep(0)
    return strategy, sent


async def reply_to_main_conversation(
    strategy: AgenticReplayStrategy, sent: list[TurnToSend], lane: int
) -> None:
    """Give the lane's main conversation the reply to the first turn it sent, so that what the turn spawns starts."""
    turn = next(turn for turn in sent if turn.lane == lane and turn.agent_depth == 0)
    reply = Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id=turn.conversation_id,
        x_correlation_id=turn.x_correlation_id,
        turn_index=turn.turn_index,
        num_turns=turn.num_turns,
        issued_at_ns=0,
    )
    await strategy.branch_orchestrator.intercept(reply)


def sent_by(lane: int, sent: list[TurnToSend]) -> list[tuple[str, int]]:
    """Each turn the lane sent, in order, as (conversation, turn index)."""
    return [
        (turn.conversation_id, turn.turn_index) for turn in sent if turn.lane == lane
    ]


@pytest.mark.parametrize(
    ("lane", "session"),
    [
        param(0, "session-0", id="at-the-loops-start"),
        # The second lane enters at 4.5 s, after the first session's last request, so it begins at the next one.
        param(1, "session-1", id="between-sessions"),
    ],
)  # fmt: skip
@pytest.mark.asyncio
async def test_execute_profiling_subagent_recorded_before_the_turn_that_spawns_it_is_sent_once(
    lane: int, session: str
) -> None:
    """Each published session records a one-turn "title" subagent a second or more before the first turn of its
    main conversation, which is the turn that spawns it. A lane that begins at a session's start took the title as
    already running: it sent the title as its first request, and again when the main conversation's first reply
    spawned it."""
    conversations = [
        *session_with_subagent("session-0", [1000, 2000, 3000], subagent_ms=[0]),
        *session_with_subagent("session-1", [7000, 8000, 9000], subagent_ms=[6000]),
    ]
    strategy, sent = await send_first_requests(conversations, lanes=2)

    await reply_to_main_conversation(strategy, sent, lane)

    assert sent_by(lane, sent) == [(session, 0), (f"{session}::subagent", 0)]


@pytest.mark.asyncio
async def test_execute_profiling_lane_entering_before_a_spawning_turn_does_not_resume_its_subagent() -> (
    None
):
    """The second lane enters at 10 s, inside the session. The subagent's first two requests are recorded before
    that, and the turn that spawns it is at 12 s. A subagent resumed at entry would be spawned again by that turn,
    and send its later requests twice."""
    conversations = session_with_subagent(
        "session-0",
        [0, 12_000, 20_000],
        subagent_ms=[4000, 8000, 11_000],
        spawning_turn=1,
    )
    strategy, sent = await send_first_requests(conversations, lanes=2)

    await reply_to_main_conversation(strategy, sent, lane=1)

    assert sent_by(1, sent) == [("session-0", 1), ("session-0::subagent", 0)]


@pytest.mark.asyncio
async def test_loop_slice_times_first_lanes_slice_turns_are_the_turns_it_sends() -> (
    None
):
    """The first lane's slice holds two turns: the subagent's, recorded at the loop's start, and the main
    conversation's first. The lane sends the main conversation's before measuring starts, and the subagent's once,
    measured."""
    conversations = session_with_subagent(
        "session-0", [1000, 5000, 6000], subagent_ms=[0]
    )
    strategy, sent = await send_first_requests(conversations, lanes=2)

    await reply_to_main_conversation(strategy, sent, lane=0)

    loop_run = strategy.loop_slice_times().loop_run
    measured = [turn for turn in sent if turn.slice_lane == 0]
    assert loop_run.slice_turns[0] == 2
    assert (loop_run.slice_turns_before_measuring[0], len(measured)) == (1, 1)
