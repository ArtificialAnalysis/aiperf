# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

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
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.conversation_source import SampledSession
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
        sent.append(strategy._mark_outside_slice(turn))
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
