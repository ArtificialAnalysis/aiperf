# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a user starts a loop in the middle of a wait for another session's request."""

import asyncio
import time

import pytest

from aiperf.common.enums import ConversationBranchMode, CreditPhase, PrerequisiteKind
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    ReplayTurnReference,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.replay_dependencies import ReplayBarrierCoordinator, ReplayIssueGate
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import TrajectorySource
from tests.unit.timing.strategies.test_agentic_replay_loop import (
    HELD_START,
    make_loop_strategy,
)


def main_with_resumed_subagent() -> DatasetMetadata:
    """One session of 12 s. The main agent starts a subagent at 0 s and waits for its second request, then for its
    last. The second of two users starts at 6 s: the main agent is waiting, and the subagent's next request is 1."""

    def turns(*at: tuple[float, list[ReplayTurnReference]]) -> list[TurnMetadata]:
        return [
            TurnMetadata(timestamp_ms=s * 1000, delay_ms=100, replay_predecessors=refs)
            for s, refs in at
        ]

    main = turns(
        (0, []), (10, [ReplayTurnReference(conversation_id="sub", turn_index=1)]), (12, [])
    )  # fmt: skip
    main[0].branch_ids = ["main:0"]
    main[2].prerequisites = [
        TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id="main:0")
    ]
    return DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=[
            ConversationMetadata(
                conversation_id="main",
                turns=main,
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
                turns=turns((1, []), (7, []), (11, [])),
                is_root=False,
            ),
        ],
    )


def subagent_with_more_work() -> DatasetMetadata:
    """The same session the other way round. At 6 s the main agent is about to send the request, at 7 s, that gives the
    subagent the work it sends at 10 s."""
    dataset = main_with_resumed_subagent()
    main, sub = dataset.conversations
    main.turns[1].timestamp_ms, main.turns[1].replay_predecessors = 7_000, []
    sub.turns[1].timestamp_ms = 10_000
    sub.turns[1].replay_predecessors = [
        ReplayTurnReference(conversation_id="main", turn_index=1)
    ]
    return dataset


class Wire:
    """The strategy's second user, with the real gate; ``sent`` is what reached the server, in order."""

    def __init__(
        self, dataset: DatasetMetadata | None = None, pause_after_failure_s: float = 0.0
    ) -> None:
        dataset = dataset or main_with_resumed_subagent()
        source = TrajectorySource(
            dataset_metadata=dataset,
            dataset_sampler=SequentialSampler(["main"]),
            concurrency=2,
            random_seed=0,
            loop=HELD_START.model_copy(
                update={"pause_after_failure_seconds": pause_after_failure_s}
            ),
        )
        self.strategy: AgenticReplayStrategy = make_loop_strategy(2, source=source)
        self.gate = ReplayIssueGate(ReplayBarrierCoordinator(dataset))
        self.gate.hold(self.strategy._sent_at_start)
        self.sent: list[TurnToSend] = []
        issuer = self.strategy.credit_issuer
        issuer.replay_gate = self.gate
        issuer.issue_credit = self.submit
        self.strategy.scheduler.execute_async = asyncio.ensure_future
        self.trajectory = source.trajectories[1]
        self.strategy.phase_started_at = time.monotonic()
        self.strategy._seed_trajectory_replay_prefix(self.trajectory)
        self.gate.activate()

    async def submit(self, turn: TurnToSend) -> bool:
        async def send() -> bool:
            self.sent.append(turn)
            return True

        return await self.gate.submit(turn, send)

    async def start(self) -> None:
        await self.strategy._dispatch_one_profiling_trajectory(self.trajectory, 1)
        self.strategy.dispatching_first_requests = False

    def requests(self) -> list[tuple[str, int]]:
        return [(t.conversation_id, t.turn_index) for t in self.sent]

    async def reply(self, turn: TurnToSend, error: str | None = None) -> None:
        credit = Credit(
            id=0,
            phase=CreditPhase.PROFILING,
            conversation_id=turn.conversation_id,
            x_correlation_id=turn.x_correlation_id,
            turn_index=turn.turn_index,
            num_turns=turn.num_turns,
            issued_at_ns=0,
            agent_depth=turn.agent_depth,
            root_correlation_id=turn.root_correlation_id,
        )
        self.strategy.observe_credit_return(credit, failed=error is not None, error=error)  # fmt: skip
        for _ in range(3):
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_start_sends_the_subagents_request_and_the_main_agents_after_it() -> None:
    wire = Wire()

    await wire.start()

    # The main agent's request is not the user's first: waiting for its reply would hold every user's start.
    assert wire.requests() == [("sub", 1)]
    assert wire.strategy.first_requests_out == {(wire.sent[0].x_correlation_id, 1)}
    # It is sent on the subagent's answer, not after the 3 s that were left of the recorded pause.
    wire.strategy.scheduler.schedule_later.assert_not_called()

    await wire.reply(wire.sent[0])

    assert wire.requests() == [("sub", 1), ("main", 1)]


@pytest.mark.asyncio
async def test_start_waiting_main_agent_stays_held_until_every_user_has_a_first_reply() -> (
    None
):
    wire = Wire()
    await wire.start()
    wire.strategy.first_requests_out.add(("another-user", 0))

    await wire.reply(wire.sent[0])

    assert wire.requests() == [("sub", 1)]


@pytest.mark.asyncio
async def test_failed_first_request_ends_the_wait_and_the_main_agents_request_is_the_retry() -> (
    None
):
    """A failed request is a request that ended: the turn that waits for it is sent, and the start goes on."""
    wire = Wire()
    await wire.start()

    await wire.reply(wire.sent[0], error="Internal server error")

    assert wire.requests() == [("sub", 1), ("main", 1)]
    main = wire.sent[1]
    assert wire.strategy.first_requests_out == {(main.x_correlation_id, 1)}
    assert wire.strategy.measuring_started_at is None

    await wire.reply(main)

    assert wire.strategy.measuring_started_at is not None


@pytest.mark.asyncio
async def test_retry_that_waits_lets_the_lanes_subagents_go_on_until_it_is_back() -> (
    None
):
    """The main agent's retry waits for a request its subagent has not sent yet, so that one has to go out."""
    wire = Wire()
    strategy = wire.strategy
    root = wire.trajectory.snapshot.states[0].root_correlation_id
    strategy._root_to_lane[root] = 1
    strategy.dispatching_first_requests = False
    strategy.lanes_retrying_first_request.add(1)
    main, sub = (
        TurnToSend(
            conversation_id=name,
            x_correlation_id=corr,
            turn_index=1,
            num_turns=3,
            agent_depth=depth,
            root_correlation_id=root,
        )
        for name, corr, depth in (("main", root, 0), ("sub", "sub", 1))
    )

    await wire.submit(main)
    assert wire.requests() == []
    await wire.submit(sub)
    assert wire.requests() == [("sub", 1)]
    await wire.reply(sub)
    assert wire.requests() == [("sub", 1), ("main", 1)]
    assert strategy.measuring_started_at is None

    await wire.reply(main)

    assert not strategy.lanes_retrying_first_request
    assert strategy.measuring_started_at is not None


@pytest.mark.asyncio
async def test_start_while_a_subagent_waits_sends_the_main_agents_request_first() -> (
    None
):
    wire = Wire(subagent_with_more_work())

    await wire.start()
    assert wire.requests() == [("main", 1)]

    await wire.reply(wire.sent[0])
    assert wire.requests() == [("main", 1), ("sub", 1)]


@pytest.mark.asyncio
async def test_turn_that_waited_for_a_failed_request_waits_out_the_lanes_pause() -> (
    None
):
    wire = Wire(pause_after_failure_s=1.0)
    strategy = wire.strategy
    await wire.start()
    root = wire.sent[0].root_correlation_id
    strategy._root_to_lane[root] = 1
    strategy._lane_failed_at[1] = time.monotonic()

    await wire.reply(wire.sent[0], error="Internal server error")

    assert wire.requests() == [("sub", 1)]
    pause_s, rest_of_the_pause = strategy.scheduler.schedule_later.call_args.args
    assert 0.9 < pause_s <= 1.0

    await rest_of_the_pause
    for _ in range(3):
        await asyncio.sleep(0)

    assert wire.requests() == [("sub", 1), ("main", 1)]


def test_main_agents_first_reply_does_not_stand_in_for_its_subagents_failed_one() -> (
    None
):
    """Without a wait the start is as it was: a lane whose subagent's first request failed needs its next root
    request, also when the main agent's own first request was still out and then comes back."""
    strategy = make_loop_strategy(2)
    strategy.dispatching_first_requests = False
    strategy.phase_started_at = time.monotonic()
    strategy._root_to_lane["main"] = 0
    strategy.first_requests_out.add(("main", 0))
    strategy.lanes_retrying_first_request.add(0)

    strategy.observe_credit_return(
        Credit(
            id=0,
            phase=CreditPhase.PROFILING,
            conversation_id="session-0",
            x_correlation_id="main",
            turn_index=0,
            num_turns=4,
            issued_at_ns=0,
        ),
        failed=False,
    )

    assert strategy.lanes_retrying_first_request == {0}
    assert strategy.measuring_started_at is None
