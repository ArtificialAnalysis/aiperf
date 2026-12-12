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
            measure_wait_cap_seconds=None,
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


def test_loop_slice_turns_leave_out_turns_of_a_session_that_began_before_the_lanes_own() -> (
    None
):
    # Session b starts while a is still running. The second lane enters b, the later of the two, so a's turn
    # inside its slice is sent by the first lane, past its own slice.
    overlapping = [
        session("a::part-1", 0, 4),  # requests at 0, 1,000, 2,000 and 3,000 s
        session("b::part-1", 1500, 4),  # requests at 1,500, 2,500, 3,500 and 4,500 s
    ]
    dataset = DatasetMetadata(
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        conversations=overlapping,
    )
    loop = TrajectorySource(
        dataset_metadata=dataset,
        dataset_sampler=SequentialSampler([c.conversation_id for c in overlapping]),
        concurrency=2,
        random_seed=0,
        loop=AGENTPERF_V2.loop.for_run(
            users=2,
            rung_hours=4500 / 3600,
            set_hours=None,
            longest_pass_seconds=None,
            measure_wait_cap_seconds=None,
        ),
        loop_requests=8,
    )

    # The first lane's slice ends at 2,250 s: three requests of a and one of b. The second lane's holds a's last
    # request, which is not its own, two of b, and b's last on the seam.
    assert loop.loop_slice_turns() == [4, 2]


def test_loop_slice_turns_stay_the_same_as_lanes_move_along_the_loop() -> None:
    # They are read when the run ends, by when every lane has moved on from the session it entered.
    loop = loop_for_rung(requests=80)
    at_the_start = loop.loop_slice_turns()

    for lane in loop._loop_lanes:
        lane.root_index, lane.laps = 1, 1

    assert loop.loop_slice_turns() == at_the_start
    assert sum(at_the_start) == 79  # every turn but the one on the seam
