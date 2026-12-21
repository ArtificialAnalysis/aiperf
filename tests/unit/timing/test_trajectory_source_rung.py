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


def loop_of_four_sessions(lanes: int, **rules: float) -> TrajectorySource:
    """Four sessions of four requests, one after another: a request every 1,000 s, the last at 15,000 s."""
    sessions = [session(f"s{k}::part-1", 4000 * k, 4) for k in range(4)]
    return loop_of(sessions, lanes, rung_hours=15_000 / 3600, requests=16, **rules)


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
    requests = [(m, i, t.timestamp_ms) for m, s in loop._metadata_lookup.items() for i, t in enumerate(s.turns)]  # fmt: skip
    measured_in_all_slices = 0
    for number, lane in enumerate(loop._loop_lanes):
        measured = []
        for lane.laps in (0, 1):
            measured += [
                (loop._loop_progress_ms(number, ms), name, turn)
                for name, turn, ms in requests
                if loop.in_slice(number, ms)
            ]
        measured_in_all_slices += len(measured)
        # Each request's pause fills the time since the one before, so requests and edges add up to the slice.
        first = min(measured, default=None)
        span_ms = max(measured)[0] - first[0] if first else 0.0
        edge_ms = loop.loop_slice_edge_ms(number, first and first[1:])
        assert edge_ms + span_ms == pytest.approx(loop.loop_slice_ms)
    # Every request is in as many slices; the one on the seam is not in the slices that end there.
    assert measured_in_all_slices == 400 * loop.slice_spacings - 1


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
