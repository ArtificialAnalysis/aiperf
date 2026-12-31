# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The held start of a loop run, through the real runner, gate, issuer and scheduler, against a scripted server."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import (
    CacheBustTarget,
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
from aiperf.common.monotonic_clock import MonotonicClock
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.dispatch import ChildDispatchResult
from aiperf.credit.messages import CreditReturn, FirstToken
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy, TimingMode
from aiperf.timing.concurrency import ConcurrencyManager
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.runner import PhaseRunner
from aiperf.timing.replay_dependencies import ReplayIssueGate
from aiperf.timing.session_tree import SessionTreeRegistry
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import TrajectorySource

pytestmark = [
    pytest.mark.looptime,
    pytest.mark.usefixtures("time_traveler_no_patch_sleep"),
]

USERS = 5
# User 1 gets its first token last, at this moment. That releases what the other four have held.
RELEASE_S = 40.0
REPLY_S = 0.5
SLOTS = 20
# When the held requests of the others go out: the user's number times 0.618034, the fraction, times 60 s.
PLACES_S = {0: 0.0, 2: 14.164, 4: 28.328, 3: 51.246}
RULES = LoopRules(
    burn_in_seconds=0,
    measure_after_first_replies=True,
    settle_from_first_tokens=True,
    settle_seconds=120,
    spread_held_seconds=60,
    measure_for_seconds=30,
    measure_for_from_users=USERS,
    set_hours=(1,),
    longest_pass_seconds=4500,
)


def loop_dataset() -> DatasetMetadata:
    """One session for each user. Its first turn starts a subagent, and its third waits for that one's two turns."""
    conversations = []
    for user in range(USERS):
        main, sub, start_ms = f"main-{user}", f"sub-{user}", 100_000.0 * user
        started = f"{main}:0"
        joined = TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id=started)
        conversations += [
            ConversationMetadata(
                conversation_id=main,
                turns=[
                    TurnMetadata(timestamp_ms=start_ms, branch_ids=[started]),
                    TurnMetadata(timestamp_ms=start_ms + 5_000, delay_ms=100),
                    TurnMetadata(
                        timestamp_ms=start_ms + 90_000,
                        delay_ms=30_000,
                        prerequisites=[joined],
                    ),
                ],
                branches=[
                    ConversationBranchInfo(
                        branch_id=started,
                        child_conversation_ids=[sub],
                        mode=ConversationBranchMode.SPAWN,
                    )
                ],
            ),
            ConversationMetadata(
                conversation_id=sub,
                is_root=False,
                agent_depth=1,
                turns=[
                    TurnMetadata(timestamp_ms=start_ms + 10_000),
                    TurnMetadata(timestamp_ms=start_ms + 50_000, delay_ms=30_000),
                ],
            ),
        ]
    return DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=conversations,
    )


class ScriptedServer:
    """In the credit router's place. Notes when each request is sent, and answers it after a set time."""

    def __init__(self, first_tokens_s: dict[int, float]) -> None:
        self.clock = MonotonicClock()
        self.first_tokens_s = first_tokens_s
        # How long some turns wait for their first token, None for one that never comes, and then for their end.
        self.slow_turns: dict[tuple[str, int], tuple[float | None, float]] = {}
        self.sent: list[tuple[float, int, str, int]] = []
        self.answers: list[asyncio.Task] = []
        self.handler: CreditCallbackHandler | None = None
        self.begin_phase = self.end_phase = MagicMock()
        self.wait_for_workers = AsyncMock()

    async def send_credit(self, credit: Credit) -> None:
        after_release_s = asyncio.get_running_loop().time() - RELEASE_S
        self.sent.append(
            (after_release_s, credit.lane, credit.conversation_id, credit.turn_index)
        )
        self.answers.append(asyncio.create_task(self._answer(credit)))

    async def _answer(self, credit: Credit) -> None:
        cancelled = False
        turn = (credit.conversation_id, credit.turn_index)
        first_token_s, rest_s = self.slow_turns.pop(
            turn, (self.first_tokens_s.pop(credit.lane, 0), REPLY_S)
        )
        try:
            await asyncio.sleep(first_token_s or 0)
            if credit.reports_first_token and first_token_s is not None:
                await self.handler.on_first_token(
                    FirstToken(
                        credit_id=credit.id,
                        phase=credit.phase,
                        ttft_ns=0,
                        x_correlation_id=credit.x_correlation_id,
                        turn_index=credit.turn_index,
                    )
                )
            await asyncio.sleep(rest_s)
        except asyncio.CancelledError:
            cancelled = True
        await self.handler.on_credit_return(
            "worker",
            CreditReturn(
                credit=credit,
                cancelled=cancelled,
                first_token_sent=credit.reports_first_token
                and first_token_s is not None,
                error="failed" if first_token_s is None else None,
            ),
        )

    async def cancel_all_credits(self) -> None:
        for answer in self.answers:
            answer.cancel()


class LoopRun:
    """One profiling phase over the dataset, started. ``first_tokens_s`` is when users 0, 2, 3 and 4 get theirs."""

    def __init__(
        self,
        first_tokens_s: tuple[float, ...] = (5, 10, 20, 30),
        *,
        rules: LoopRules = RULES,
        duration_s: float = 1000,
        idle_cap_s: float | None = None,
    ) -> None:
        dataset = loop_dataset()
        self.server = ScriptedServer(
            {1: RELEASE_S, **dict(zip((0, 2, 3, 4), first_tokens_s, strict=True))}
        )
        self.slots = ConcurrencyManager()
        trees = SessionTreeRegistry(self.slots)
        self.server.handler = CreditCallbackHandler(
            self.slots, session_tree_registry=trees
        )
        cfg = MagicMock()
        cfg.get_cache_bust_target.return_value = CacheBustTarget.NONE
        cfg.get_profiling_phases.return_value = [
            SimpleNamespace(system_idle_gap_cap_seconds=idle_cap_s)
        ]
        cfg.get_default_dataset.return_value = SimpleNamespace()
        self.runner = PhaseRunner(
            config=CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.AGENTIC_REPLAY,
                concurrency=USERS,
                prefill_concurrency=SLOTS,
                request_concurrency=SLOTS,
                expected_duration_sec=duration_s,
                grace_period_sec=300,
            ),
            conversation_source=TrajectorySource(
                dataset_metadata=dataset,
                dataset_sampler=SequentialSampler([f"main-{u}" for u in range(USERS)]),
                concurrency=USERS,
                random_seed=0,
                loop=rules,
            ),
            phase_publisher=AsyncMock(),
            credit_router=self.server,
            concurrency_manager=self.slots,
            callback_handler=self.server.handler,
            run=SimpleNamespace(cfg=cfg, benchmark_id="test"),
            session_tree_registry=trees,
        )
        self.refused: list[str] = []
        orchestrator = self.runner._branch_orchestrator

        async def child_refused(x_correlation_id: str) -> None:
            self.refused.append(x_correlation_id)
            await orchestrator.on_child_stopped(x_correlation_id)

        self.runner._credit_issuer.replay_gate.set_child_refused(child_refused)
        self.finished = asyncio.create_task(self.runner.run(is_final_phase=True))

    @property
    def strategy(self) -> AgenticReplayStrategy:
        (handler,) = self.server.handler._phase_handlers.values()
        return handler.strategy

    def sent_between(self, start_s: float, end_s: float) -> list[tuple]:
        """The requests sent in that stretch of time after the release."""
        return [sent for sent in self.server.sent if start_s <= sent[0] < end_s]

    def held_sent(self) -> list[tuple]:
        """The held requests, two for each user in ``PLACES_S``: the first two it sends from the release on."""
        since_release = self.sent_between(0, 60)
        return [
            sent
            for user in PLACES_S
            for sent in [sent for sent in since_release if sent[1] == user][:2]
        ]

    def waiting_subagents(self) -> list[str]:
        """The correlation ids of the subagents whose held turn has not gone out."""
        held = [held.turn for held in self.runner._credit_issuer.replay_gate._held]
        return [turn.x_correlation_id for turn in held if turn.agent_depth > 0]

    def free_slots(self) -> list[int]:
        """Free session, prefill and request slots."""
        limiters = (
            self.slots._session_limiter,
            self.slots._prefill_limiter,
            self.slots._request_limiter,
        )
        return [limiter._global_limit.effective_slots for limiter in limiters]


def held_turns(user: int) -> list[tuple[str, int]]:
    """In the order they were recorded. They come to the gate the other way round."""
    return [(f"main-{user}", 1), (f"sub-{user}", 0)]


EACH_AT_ITS_PLACE = [
    (pytest.approx(place_s, abs=0.001), user, *turn)
    for user, place_s in PLACES_S.items()
    for turn in held_turns(user)
]


@pytest.mark.parametrize("first_tokens_s", [(5, 10, 20, 30), (30, 5, 20, 10)])
async def test_held_requests_go_out_by_user_at_the_same_moments_whatever_order_first_replies_end_in(
    first_tokens_s: tuple[float, ...],
) -> None:
    run = LoopRun(first_tokens_s)

    await asyncio.sleep(RELEASE_S + 60)

    assert run.held_sent() == EACH_AT_ITS_PLACE
    # User 1 had nothing held. What becomes ready during the minute goes out at once.
    assert run.sent_between(0.1, 10) == [
        (pytest.approx(REPLY_S), 1, "sub-1", 0),
        (pytest.approx(REPLY_S + 0.1), 1, "main-1", 1),
    ]


async def test_measuring_starts_the_settling_time_after_the_release() -> None:
    run = LoopRun()
    await asyncio.sleep(RELEASE_S)
    strategy = run.strategy

    await run.finished

    loop_run = strategy.loop_slice_times().loop_run
    settled_s = (
        loop_run.window.start_ns - loop_run.first_replies_ns
    ) / NANOS_PER_SECOND
    assert settled_s == pytest.approx(120)
    assert loop_run.window.ended_by == "time"
    assert run.refused == []
    assert run.free_slots() == [USERS, SLOTS, SLOTS]


async def test_idle_skip_does_not_shorten_the_minute() -> None:
    run = LoopRun(idle_cap_s=0.1)

    await asyncio.sleep(RELEASE_S + 60)

    assert run.held_sent() == EACH_AT_ITS_PLACE
    # The server had nothing to do, so recorded pauses were skipped meanwhile.
    assert run.strategy._idle_skips


async def test_run_too_small_for_a_measuring_time_sends_every_held_request_at_the_release() -> (
    None
):
    run = LoopRun(rules=RULES.model_copy(update={"measure_for_from_users": USERS + 1}))

    await asyncio.sleep(RELEASE_S + 60)

    # Such a run waits for the end of the last first reply. The order is that in which the requests became ready.
    assert run.sent_between(0, REPLY_S + 0.001)[:8] == [
        (pytest.approx(REPLY_S), user, *turn)
        for user in (0, 2, 3, 4)
        for turn in reversed(held_turns(user))
    ]


@pytest.mark.parametrize("ended_by", ["stop", "run_limit"])
async def test_run_that_ends_during_the_minute_refuses_what_still_waits_and_finishes(
    ended_by: str,
) -> None:
    run = LoopRun(duration_s=RELEASE_S + 20 if ended_by == "run_limit" else 1000)
    await asyncio.sleep(RELEASE_S + 19.9)
    strategy, waiting = run.strategy, run.waiting_subagents()
    await asyncio.sleep(0.1)

    if ended_by == "stop":
        strategy.stop_run("context_overflow", "The server refused a prompt.")
    # It waits for no parent whose subagent was refused: that would take the 300 s of grace.
    stats = await asyncio.wait_for(run.finished, timeout=5)
    await asyncio.sleep(60)

    assert run.sent_between(20, 1000) == []
    # Users 4 and 3 were still waiting for their moment.
    assert len(waiting) == 2
    assert sorted(run.refused) == sorted(waiting)
    assert run.free_slots() == [USERS, SLOTS, SLOTS]
    assert stats.requests_completed == len(run.server.sent)


async def test_cancel_during_the_minute_sends_nothing_more_and_refuses_what_waits_once() -> (
    None
):
    run = LoopRun()
    await asyncio.sleep(RELEASE_S + 20)
    waiting = run.waiting_subagents()

    await run.server.cancel_all_credits()
    run.runner.cancel()
    await asyncio.sleep(60)

    assert run.sent_between(20, 1000) == []
    assert len(waiting) == 2
    assert sorted(run.refused) == sorted(waiting)
    assert run.free_slots()[1:] == [SLOTS, SLOTS]
    run.finished.cancel()


async def test_held_subagent_turn_refused_at_its_moment_is_cleaned_up_once() -> None:
    """The run can stop just before a held turn's moment, and the gate be cancelled just after it."""
    gate = ReplayIssueGate(None)
    refused = AsyncMock()
    gate.set_child_refused(refused)
    gate.hold(lambda turn: False)
    turn = TurnToSend(
        conversation_id="sub", x_correlation_id="sub", turn_index=0, num_turns=1
    )
    result = await gate.submit(
        turn,
        AsyncMock(return_value=ChildDispatchResult.REJECTED),
        child_refusal_cleanup=True,
        retained_result=ChildDispatchResult.DEFERRED,
    )
    assert result is ChildDispatchResult.DEFERRED
    ((_, send),) = gate.release()

    await send()
    await gate.cancel(notify_refused=True)

    refused.assert_awaited_once_with("sub")
