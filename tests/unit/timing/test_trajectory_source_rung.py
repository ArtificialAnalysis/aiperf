# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.trajectory_source import TrajectorySource


def session(name: str, start_s: float, turns: int) -> ConversationMetadata:
    """A session whose requests are 1,000 s apart."""
    return ConversationMetadata(
        conversation_id=name,
        turns=[
            TurnMetadata(timestamp_ms=1000.0 * (start_s + i * 1000.0), delay_ms=100)
            for i in range(turns)
        ],
    )


LAST_REQUEST_S = 40_010 + 39 * 1000.0
# The rung is sessions a and b: 80 requests. Its hours run to the end of its last reply, 7 s after that request
# was sent, and a one-request session starts and ends inside those 7 s.
SESSIONS = [
    session("a::part-1", 0, 40),
    session("b::part-1", 40_010, 40),
    session("c::part-1", LAST_REQUEST_S + 6.5, 1),
    session("c::part-2", LAST_REQUEST_S + 60, 40),
]
RUNG_HOURS = (LAST_REQUEST_S + 7.0) / 3600


def loop_for_rung(requests: int | None) -> TrajectorySource:
    dataset = DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL, conversations=SESSIONS
    )
    return TrajectorySource(
        dataset_metadata=dataset,
        dataset_sampler=SequentialSampler([c.conversation_id for c in SESSIONS]),
        concurrency=4,
        random_seed=0,
        loop=AGENTPERF_V2.loop.for_run(
            users=4,
            rung_hours=RUNG_HOURS,
            set_hours=None,
            longest_pass_seconds=None,
            measure_for_seconds=None,
            measure_wait_cap_seconds=None,
            first_token_wait_cap_seconds=None,
        ),
        loop_requests=requests,
    )


def test_loop_short_session_just_past_the_rung_is_not_taken_into_it() -> None:
    # By its end alone the one-request session is nearest the rung's hours, which would make 81 requests.
    loop = loop_for_rung(requests=80)

    assert loop._loop_roots == ["a::part-1", "b::part-1"]
    assert len(loop._loop_turns) == 80


def test_loop_file_that_holds_no_set_of_the_rungs_size_is_refused() -> None:
    with pytest.raises(ValueError, match="do not match"):
        loop_for_rung(requests=79)
