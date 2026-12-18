# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import (
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
)
from aiperf.common.scenario.base import LoopRules
from aiperf.credit.structs import TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy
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
