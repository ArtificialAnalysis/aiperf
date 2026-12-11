# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.messages import MetricRecordsData
from aiperf.common.models import ErrorDetails
from aiperf.common.models.dataset_models import (
    ConversationMetadata,
    DatasetMetadata,
    RecordedTokens,
    TurnMetadata,
)
from aiperf.common.models.loop_slice_times import LoopSliceTimes
from aiperf.common.models.record_models import MetricRecordMetadata
from aiperf.common.models.run_check_models import RunCheck
from aiperf.metrics.run_checks import RunChecksAccumulator
from aiperf.plugin.enums import DatasetSamplingStrategy
from tests.unit.conftest import make_benchmark_run

BIN_S = 300
RECORDED_PROMPTS = [10_000, 20_000, 30_000, 25_000, 35_000]


def make_record(
    start_s: float,
    end_s: float,
    *,
    output: int | None = None,
    turn: int = 0,
    prompt: int | None = None,
    cached: int | None = None,
    failed: bool = False,
) -> MetricRecordsData:
    """A profiling request whose first token arrives 1 s after it starts."""
    metrics: dict[str, int] = {}
    if output is not None:
        metrics |= {
            "output_sequence_length": output,
            "time_to_first_token": NANOS_PER_SECOND,
        }
    if prompt is not None:
        metrics["usage_prompt_tokens"] = prompt
    if cached is not None:
        metrics["usage_prompt_cache_read_tokens"] = cached
    return MetricRecordsData(
        metadata=MetricRecordMetadata(
            session_num=0,
            conversation_id="session",
            turn_index=turn,
            request_start_ns=int(start_s * NANOS_PER_SECOND),
            request_end_ns=int(end_s * NANOS_PER_SECOND),
            worker_id="worker",
            record_processor_id="processor",
            benchmark_phase="profiling",
        ),
        metrics=metrics,
        error=ErrorDetails(message="failed") if failed else None,
    )


def lane_requests(
    lanes: int, start_s: int, end_s: int, *, rate: int, failed: bool = False
) -> list[MetricRecordsData]:
    """Back-to-back 60 s requests per lane, each decoding at `rate` tokens/s."""
    return [
        make_record(t, t + 60, output=None if failed else rate * 59 + 1, failed=failed)
        for _ in range(lanes)
        for t in range(start_s, end_s, 60)
    ]


def find_check(accumulator: RunChecksAccumulator, name: str) -> RunCheck:
    return next(c for c in accumulator.run_checks(0) if c.name == name)


@pytest.fixture
def accumulator() -> RunChecksAccumulator:
    accumulator = RunChecksAccumulator(
        run=make_benchmark_run(extra={"scenario": "agentperf-v2"})
    )
    accumulator.on_dataset_configured(
        DatasetMetadata(
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
            conversations=[
                ConversationMetadata(
                    conversation_id="session",
                    turns=[
                        TurnMetadata(
                            recorded_tokens=RecordedTokens(input=n, output=100)
                        )
                        for n in RECORDED_PROMPTS
                    ],
                )
            ],
        )
    )
    return accumulator


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turns, cached, status, value",
    [
        param([0, 1, 2, 3, 4], [0, 10_000, 20_000, 0, 25_000], RunCheckStatus.OK, 0.0, id="cache-kept"),
        param([0, 1, 2, 3, 4], [0, 4_999, 20_000, 0, 25_000], RunCheckStatus.WARN, 100 / 3, id="one-of-three-missed"),
        param([0, 1, 2, 3, 4], [0, 0, 0, 0, 0], RunCheckStatus.WARN, 100.0, id="cache-lost"),
        param([0, 1, 2, 3, 4], [None] * 5, RunCheckStatus.UNAVAILABLE, None, id="cache-not-reported"),
        param([0, 3], [0, 0], RunCheckStatus.UNAVAILABLE, None, id="no-follow-on-turns"),
    ],
)  # fmt: skip
async def test_cache_misses_grades_follow_on_turns(
    accumulator: RunChecksAccumulator,
    turns: list[int],
    cached: list[int | None],
    status: RunCheckStatus,
    value: float | None,
) -> None:
    for turn, cached_tokens in zip(turns, cached, strict=True):
        await accumulator.process_record(
            make_record(
                turn,
                turn + 1,
                output=100,
                turn=turn,
                prompt=RECORDED_PROMPTS[turn],
                cached=cached_tokens,
            )
        )

    check = find_check(accumulator, "cache_misses")

    assert check.status == status
    assert check.value == pytest.approx(value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "third_bin, status",
    [
        param({"lanes": 1, "rate": 100}, RunCheckStatus.OK, id="demand-lull"),
        param({"lanes": 0, "rate": 100}, RunCheckStatus.OK, id="nothing-in-flight"),
        param({"lanes": 4, "rate": 20}, RunCheckStatus.WARN, id="slowdown-under-steady-load"),
        param({"lanes": 4, "rate": 100, "failed": True}, RunCheckStatus.WARN, id="requests-failing"),
    ],
)  # fmt: skip
async def test_throughput_collapse_grades_output_per_request_in_flight(
    accumulator: RunChecksAccumulator, third_bin: dict, status: RunCheckStatus
) -> None:
    accumulator.set_loop_slice_times(
        LoopSliceTimes(edge_ms=[], measured_window_ns=(0, 4 * BIN_S * NANOS_PER_SECOND))
    )
    records = (
        lane_requests(4, 0, 2 * BIN_S, rate=100)
        + lane_requests(start_s=2 * BIN_S, end_s=3 * BIN_S, **third_bin)
        + lane_requests(4, 3 * BIN_S, 4 * BIN_S, rate=100)
    )
    for record in records:
        await accumulator.process_record(record)

    assert find_check(accumulator, "throughput_collapse").status == status
