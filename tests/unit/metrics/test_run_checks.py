# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CreditPhase, RunCheckStatus
from aiperf.common.messages import MetricRecordsData
from aiperf.common.models import (
    ConversationMetadata,
    DatasetMetadata,
    ErrorDetails,
    MetricRecordMetadata,
    TurnMetadata,
)
from aiperf.common.models.dataset_models import RecordedTokens
from aiperf.common.models.loop_slice_times import LoopSliceTimes
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    CounterSeries,
    CounterStats,
    GaugeMetricData,
    GaugeSeries,
    GaugeStats,
    ServerMetricsEndpointSummary,
    ServerMetricsResults,
)
from aiperf.exporters.aggregate.aggregate_base_exporter import (
    compute_submission_outcome,
)
from aiperf.metrics.run_checks import RunChecksAccumulator, check_acceptance_length
from aiperf.plugin.enums import DatasetSamplingStrategy, EndpointType
from tests.unit.conftest import make_benchmark_run


def make_record(
    *,
    start_s: float = 0.0,
    end_s: float = 10.0,
    output_tokens: int | None = 100,
    max_tokens: int | None = 1000,
    ttft_s: float = 1.0,
    latency_s: float | None = 10.0,
    prompt_tokens: int | None = None,
    compression_pct: float | None = None,
    conversation_id: str = "session",
    turn_index: int = 0,
    outside_slice: bool = False,
    error: ErrorDetails | None = None,
    was_cancelled: bool = False,
    phase: CreditPhase = CreditPhase.PROFILING,
) -> MetricRecordsData:
    metrics = {
        "output_sequence_length": output_tokens,
        "requested_osl": max_tokens,
        "time_to_first_token": int(ttft_s * NANOS_PER_SECOND),
        "request_latency": None
        if latency_s is None
        else int(latency_s * NANOS_PER_SECOND),
        "usage_prompt_tokens": prompt_tokens,
        "capped_reply_compression": compression_pct,
    }
    return MetricRecordsData(
        metadata=MetricRecordMetadata(
            session_num=0,
            request_start_ns=int(start_s * NANOS_PER_SECOND),
            request_end_ns=int(end_s * NANOS_PER_SECOND),
            conversation_id=conversation_id,
            turn_index=turn_index,
            record_processor_id="rp",
            benchmark_phase=phase,
            worker_id="worker",
            outside_slice=outside_slice,
            was_cancelled=was_cancelled,
        ),
        metrics={tag: value for tag, value in metrics.items() if value is not None},
        error=error,
    )


def dataset(turns: list[tuple[int | None, int | None]]) -> DatasetMetadata:
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="session",
                turns=[
                    TurnMetadata(
                        recorded_tokens=RecordedTokens(
                            output_tokens=output_tokens, input_tokens=input_tokens
                        )
                    )
                    for output_tokens, input_tokens in turns
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@pytest.fixture
def accumulator() -> RunChecksAccumulator:
    return RunChecksAccumulator(
        make_benchmark_run(
            endpoint_type=EndpointType.CHAT,
            streaming=True,
            extra={"scenario": "agentperf-v2"},
        )
    )


async def check_named(
    accumulator: RunChecksAccumulator,
    name: str,
    records: list[MetricRecordsData],
    context_overflow_count: int = 0,
):
    for record in records:
        await accumulator.process_record(record)
    checks = accumulator.run_checks(context_overflow_count)
    return next(check for check in checks if check.name == name)


@pytest.mark.asyncio
async def test_run_checks_without_scenario_returns_none() -> None:
    accumulator = RunChecksAccumulator(
        make_benchmark_run(endpoint_type=EndpointType.CHAT)
    )
    await accumulator.process_record(make_record())
    assert accumulator.run_checks(0) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outputs, expected_ratio, expected_status",
    [
        param([95, 100], 0.975, RunCheckStatus.OK, id="normal"),
        param([120, 130], 1.25, RunCheckStatus.WARN, id="longer"),
        param([50, 60], 0.55, RunCheckStatus.FAIL, id="much-shorter"),
    ],
)  # fmt: skip
async def test_output_vs_recorded_grades_run_total(
    accumulator: RunChecksAccumulator,
    outputs: list[int],
    expected_ratio: float,
    expected_status: RunCheckStatus,
) -> None:
    accumulator.on_dataset_configured(dataset([(100, None), (100, None)]))
    records = [
        make_record(output_tokens=output, turn_index=index)
        for index, output in enumerate(outputs)
    ]
    check = await check_named(accumulator, "output_vs_recorded", records)
    assert check.status == expected_status
    assert check.value == pytest.approx(expected_ratio)


@pytest.mark.asyncio
async def test_output_vs_recorded_caps_recording_at_turn_max_tokens(
    accumulator: RunChecksAccumulator,
) -> None:
    accumulator.on_dataset_configured(dataset([(50_000, None)]))
    record = make_record(output_tokens=32_768, max_tokens=32_768)
    check = await check_named(accumulator, "output_vs_recorded", [record])
    assert check.value == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_output_vs_recorded_without_recording_is_unavailable(
    accumulator: RunChecksAccumulator,
) -> None:
    accumulator.on_dataset_configured(dataset([(None, None)]))
    check = await check_named(accumulator, "output_vs_recorded", [make_record()])
    assert check.status == RunCheckStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_output_vs_recorded_ignores_replies_outside_slice(
    accumulator: RunChecksAccumulator,
) -> None:
    accumulator.on_dataset_configured(dataset([(100, None), (100, None)]))
    records = [
        make_record(output_tokens=100, turn_index=0),
        make_record(output_tokens=900, turn_index=1, outside_slice=True),
    ]
    check = await check_named(accumulator, "output_vs_recorded", records)
    assert check.value == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_capped_replies_grade_reply_and_token_shares(
    accumulator: RunChecksAccumulator,
) -> None:
    records = [make_record(output_tokens=100) for _ in range(98)]
    records += [make_record(output_tokens=1000, max_tokens=1000) for _ in range(2)]
    for record in records:
        await accumulator.process_record(record)
    checks = {check.name: check for check in accumulator.run_checks(0)}

    assert checks["replies_at_cap"].value == pytest.approx(2.0)
    assert checks["replies_at_cap"].status == RunCheckStatus.WARN
    assert checks["output_in_capped_replies"].value == pytest.approx(
        100.0 * 2000 / 11800
    )
    assert checks["output_in_capped_replies"].status == RunCheckStatus.FAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loops, expected_status",
    [
        param(0, RunCheckStatus.OK, id="none"),
        param(1, RunCheckStatus.WARN, id="one-in-1000"),
        param(6, RunCheckStatus.FAIL, id="over-half-a-percent"),
    ],
)  # fmt: skip
async def test_looping_replies_counts_capped_replies_that_compress_by_over_80_pct(
    accumulator: RunChecksAccumulator, loops: int, expected_status: RunCheckStatus
) -> None:
    records = [make_record() for _ in range(1000 - loops - 1)]
    records.append(
        make_record(output_tokens=1000, max_tokens=1000, compression_pct=70.0)
    )
    records += [
        make_record(output_tokens=1000, max_tokens=1000, compression_pct=95.0)
        for _ in range(loops)
    ]
    check = await check_named(accumulator, "looping_replies", records)
    assert check.status == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stalled_bins, expected_status",
    [
        param([], RunCheckStatus.OK, id="steady"),
        param([3], RunCheckStatus.WARN, id="one-stall"),
        param([2, 3, 4], RunCheckStatus.FAIL, id="three-stalls"),
    ],
)  # fmt: skip
async def test_throughput_collapse_counts_bins_under_half_the_median(
    accumulator: RunChecksAccumulator,
    stalled_bins: list[int],
    expected_status: RunCheckStatus,
) -> None:
    accumulator.set_loop_slice_times(
        LoopSliceTimes(edge_ms=[], measured_window_ns=(0, 3600 * NANOS_PER_SECOND))
    )
    records = []
    for minute in range(60):
        tokens = 100 if minute // 5 in stalled_bins else 1000
        records.append(
            make_record(
                start_s=minute * 60, end_s=minute * 60 + 61, output_tokens=tokens
            )
        )
    check = await check_named(accumulator, "throughput_collapse", records)
    assert check.status == expected_status
    assert check.value == len(stalled_bins)


@pytest.mark.asyncio
async def test_throughput_collapse_counts_load_replies_outside_slice(
    accumulator: RunChecksAccumulator,
) -> None:
    accumulator.set_loop_slice_times(
        LoopSliceTimes(edge_ms=[], measured_window_ns=(0, 1800 * NANOS_PER_SECOND))
    )
    records = [
        make_record(
            start_s=minute * 60,
            end_s=minute * 60 + 61,
            output_tokens=1000,
            outside_slice=minute >= 15,
        )
        for minute in range(30)
    ]
    check = await check_named(accumulator, "throughput_collapse", records)
    assert check.status == RunCheckStatus.OK


@pytest.mark.asyncio
async def test_throughput_collapse_under_two_bins_is_unavailable(
    accumulator: RunChecksAccumulator,
) -> None:
    records = [make_record(start_s=0, end_s=60), make_record(start_s=400, end_s=460)]
    check = await check_named(accumulator, "throughput_collapse", records)
    assert check.status == RunCheckStatus.UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "latency_s, expected_share, expected_status",
    [
        param(9.95, 0.5, RunCheckStatus.OK, id="normal"),
        param(9.5, 5.0, RunCheckStatus.WARN, id="parser-holds-text"),
        param(8.0, 20.0, RunCheckStatus.FAIL, id="forced-tail"),
    ],
)  # fmt: skip
async def test_time_after_last_content_is_share_of_request_time(
    accumulator: RunChecksAccumulator,
    latency_s: float,
    expected_share: float,
    expected_status: RunCheckStatus,
) -> None:
    records = [make_record(start_s=0, end_s=10, latency_s=latency_s)]
    check = await check_named(accumulator, "time_after_last_content", records)
    assert check.value == pytest.approx(expected_share)
    assert check.status == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "served, expected_status",
    [
        param(1010, RunCheckStatus.OK, id="within-3pct"),
        param(950, RunCheckStatus.WARN, id="5pct-short"),
        param(1200, RunCheckStatus.FAIL, id="20pct-long"),
    ],
)  # fmt: skip
async def test_prompt_vs_recorded_grades_both_directions(
    accumulator: RunChecksAccumulator, served: int, expected_status: RunCheckStatus
) -> None:
    accumulator.on_dataset_configured(dataset([(None, 1000)]))
    check = await check_named(
        accumulator, "prompt_vs_recorded", [make_record(prompt_tokens=served)]
    )
    assert check.status == expected_status
    assert check.value == pytest.approx(100.0 * (served / 1000 - 1))


@pytest.mark.asyncio
async def test_failed_requests_counts_overflows_and_load_errors_but_not_cancellations(
    accumulator: RunChecksAccumulator,
) -> None:
    error = ErrorDetails(code=500, message="boom")
    records = [make_record() for _ in range(196)]
    records.append(make_record(error=error))
    records.append(make_record(error=error, outside_slice=True))
    records.append(
        make_record(
            error=ErrorDetails(code=499, message="cancelled"), was_cancelled=True
        )
    )
    records.append(make_record(error=error, phase=CreditPhase.WARMUP))
    check = await check_named(
        accumulator, "failed_requests", records, context_overflow_count=2
    )
    assert check.value == pytest.approx(100.0 * 4 / 200)
    assert check.status == RunCheckStatus.FAIL


def test_check_acceptance_length_reads_sglang_gauge() -> None:
    summary = ServerMetricsEndpointSummary.model_construct(
        endpoint_url="http://localhost:8000/metrics",
        metrics={
            "sglang:spec_accept_length": GaugeMetricData(
                description="accept length",
                series=[GaugeSeries(stats=GaugeStats(avg=3.4))],
            )
        },
    )
    results = ServerMetricsResults.model_construct(endpoint_summaries={"a": summary})
    check = check_acceptance_length(results, None)
    assert check.status == RunCheckStatus.OK
    assert check.value == pytest.approx(3.4)


def test_check_acceptance_length_computes_vllm_counters() -> None:
    summary = ServerMetricsEndpointSummary.model_construct(
        endpoint_url="http://localhost:8000/metrics",
        metrics={
            "vllm:spec_decode_num_accepted_tokens": CounterMetricData(
                description="accepted",
                series=[CounterSeries(stats=CounterStats(total=300.0))],
            ),
            "vllm:spec_decode_num_drafts": CounterMetricData(
                description="drafts",
                series=[CounterSeries(stats=CounterStats(total=100.0))],
            ),
        },
    )
    results = ServerMetricsResults.model_construct(endpoint_summaries={"a": summary})
    check = check_acceptance_length(results, None)
    assert check.value == pytest.approx(4.0)


def test_check_acceptance_length_reads_pooled_histogram() -> None:
    check = check_acceptance_length(None, {0: 1, 2: 1})
    assert check.status == RunCheckStatus.OK
    assert check.value == pytest.approx(2.0)


def test_check_acceptance_length_missing_warns() -> None:
    check = check_acceptance_length(None, None)
    assert check.status == RunCheckStatus.WARN
    assert check.value is None


def test_compute_submission_outcome_failed_run_check_invalidates_submission() -> None:
    valid, reasons = compute_submission_outcome(
        scenario_name="agentperf-v2",
        validator_submission_valid=True,
        failed_run_checks=["replies_at_cap"],
    )
    assert valid is False
    assert reasons == ["run_check_failed:replies_at_cap"]
