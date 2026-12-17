# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.trajectory_source import TrajectorySource


def session(
    name: str, start_s: float, turns: int, gap_s: float = 1000.0, pause_s: float = 0.1
) -> ConversationMetadata:
    return ConversationMetadata(
        conversation_id=name,
        turns=[
            TurnMetadata(
                timestamp_ms=1000.0 * (start_s + i * gap_s), delay_ms=1000.0 * pause_s
            )
            for i in range(turns)
        ],
    )


def loop_of(
    sessions: list[ConversationMetadata],
    lanes: int,
    rung_hours: float,
    requests: int | None,
    **rules: float,
) -> TrajectorySource:
    return TrajectorySource(
        dataset_metadata=DatasetMetadata(
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL, conversations=sessions
        ),
        dataset_sampler=SequentialSampler([c.conversation_id for c in sessions]),
        concurrency=lanes,
        random_seed=0,
        loop=AGENTPERF_V2.loop.model_copy(update={"rung_hours": rung_hours, **rules}),
        loop_requests=requests,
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
    return loop_of(SESSIONS, lanes=4, rung_hours=RUNG_HOURS, requests=requests)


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
    loop = loop_of(overlapping, lanes=2, rung_hours=4500 / 3600, requests=8)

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


def loop_of_four_sessions(lanes: int, **rules: float) -> TrajectorySource:
    """Four sessions of four requests, one after another: a request every 1,000 s, the last at 15,000 s."""
    sessions = [session(f"s{k}::part-1", 4000 * k, 4) for k in range(4)]
    return loop_of(sessions, lanes, rung_hours=15_000 / 3600, requests=16, **rules)


def test_loop_slice_turns_lane_that_enters_inside_a_session_counts_from_there() -> None:
    # Three lanes: slices of 5,000 s. The second enters at 5,000 s, inside the second session; the third at
    # 10,000 s, inside the third.
    assert loop_of_four_sessions(lanes=3).loop_slice_turns() == [5, 5, 5]


def test_loop_slice_turns_lane_that_enters_between_sessions_counts_from_the_next_one() -> (
    None
):
    # Four lanes: slices of 3,750 s. The second enters at 3,750 s, after the first session's last request at
    # 3,000 s and before the second session's first at 4,000 s. The last slice holds the request on the seam.
    assert loop_of_four_sessions(lanes=4).loop_slice_turns() == [4, 4, 4, 3]


def test_loop_slice_turns_with_a_burn_in_count_the_slice_the_lane_reaches_after_it() -> (
    None
):
    # The first lane starts 500 s before the loop's start, which is in the last session, and reaches its own
    # slice on its next pass. Its slice still holds the first eight requests.
    loop = loop_of_four_sessions(lanes=2, burn_in_seconds=500)

    # The second lane's slice holds the other eight, less the one on the seam.
    assert loop.loop_slice_turns() == [8, 7]


@pytest.mark.parametrize("burn_in_seconds", [10_000, 20_000])
def test_loop_slice_turns_with_a_burn_in_longer_than_a_slice_or_the_loop_are_the_same(
    burn_in_seconds: float,
) -> None:
    # Each lane passes through part of its own slice during burn-in, and comes by it again on the pass it
    # measures. With a burn-in longer than the whole loop, that is its third pass.
    loop = loop_of_four_sessions(lanes=2, burn_in_seconds=burn_in_seconds)

    assert loop.loop_slice_turns() == [8, 7]


def loop_of_minutes(lanes: int, **rules: float) -> TrajectorySource:
    """Four sessions of 100 requests, a minute's pause before each: a loop of 399 minutes."""
    sessions = [
        session(f"s{k}::part-1", 6000 * k, 100, gap_s=60, pause_s=60) for k in range(4)
    ]
    return loop_of(sessions, lanes, rung_hours=399 / 60, requests=400, **rules)


@pytest.mark.parametrize(
    ("lanes", "spacings"),
    [
        pytest.param(20, 1, id="slice-longer-than-15-minutes"),
        pytest.param(26, 1, id="slice-that-reaches-15-minutes"),
        pytest.param(27, 2, id="slice-a-little-short-of-15-minutes"),
        pytest.param(100, 4, id="four-spacings-reach-15-minutes"),
        pytest.param(1500, 57, id="more-users-than-requests"),
    ],
)  # fmt: skip
def test_loop_slice_is_the_fewest_whole_spacings_that_reach_15_minutes(
    lanes: int, spacings: int
) -> None:
    loop = loop_of_minutes(lanes)

    assert loop.slice_spacings == spacings
    assert loop.loop_slice_ms == pytest.approx(spacings * 399 * 60_000 / lanes)
    # However long the slices, the lanes start evenly spaced along the loop.
    starts_ms = [lane.entry_ms for lane in loop._loop_lanes]
    assert starts_ms == pytest.approx([n * 399 * 60_000 / lanes for n in range(lanes)])


def test_loop_slice_a_hair_short_of_the_least_is_not_doubled() -> None:
    # The loop ends where its last request starts, so a rung sized to 15 minutes a lane holds a little less.
    loop = loop_of_minutes(lanes=20, min_slice_seconds=399 * 3.0 + 5)

    assert loop.slice_spacings == 1


def test_loop_slice_of_a_run_that_measures_whole_slices_stays_one_spacing() -> None:
    # The lanes of such a run cover the loop once between them, whatever its length.
    loop = loop_of_four_sessions(lanes=15, min_slice_seconds=5000)

    assert loop.slice_spacings == 1


@pytest.mark.parametrize("lanes", [20, 100, 1500])
def test_loop_slices_hold_each_request_as_many_times_and_fill_their_time(
    lanes: int,
) -> None:
    loop = loop_of_minutes(lanes)
    counts = loop.loop_slice_turns()
    requests = [(m, i, t.timestamp_ms) for m, s in loop._metadata_lookup.items() for i, t in enumerate(s.turns)]  # fmt: skip
    for number, lane in enumerate(loop._loop_lanes):
        measured = []
        for lane.laps in (0, 1):
            measured += [
                (loop._loop_progress_ms(number, ms), name, turn)
                for name, turn, ms in requests
                if loop.in_slice(number, ms)
            ]
        assert counts[number] == len(measured)
        # Each request's pause fills the time since the one before, so requests and edges add up to the slice.
        first = min(measured, default=None)
        span_ms = max(measured)[0] - first[0] if first else 0.0
        edge_ms = loop.loop_slice_edge_ms(number, first and first[1:])
        assert edge_ms + span_ms == pytest.approx(loop.loop_slice_ms)
    # Every request is in as many slices; the one on the seam is not in the slices that end there.
    assert sum(counts) == 400 * loop.slice_spacings - 1


def test_loop_slice_edge_with_nothing_measured_counts_a_pause_that_spans_spacings() -> (
    None
):
    # Session b's requests fall inside the long pause before a's second, at 4,000 s.
    sessions = [
        session("a::part-1", 0, 2, gap_s=4000, pause_s=1500),
        session("b::part-1", 3500, 2, gap_s=200),
        session("c::part-1", 8000, 1),
    ]
    loop = loop_of(sessions, lanes=20, rung_hours=8000 / 3600, requests=5)

    # A slice of three 400 s spacings, from 3,200 s to 4,400 s
    assert loop.slice_spacings == 3
    assert loop.loop_slice_edge_ms(8, None) == pytest.approx(800_000)
