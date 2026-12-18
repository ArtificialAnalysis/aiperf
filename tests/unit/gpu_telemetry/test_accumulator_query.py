# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GPUTelemetryAccumulator.process_record() and query_time_range()."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from aiperf.common.accumulator_protocols import AccumulatorProtocol
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.gpu_telemetry.accumulator import GPUTelemetryAccumulator
from aiperf.plugin.enums import EndpointType
from tests.unit.conftest import make_run_from_cli
from tests.unit.post_processors.conftest import make_telemetry_record


@pytest.fixture
def accumulator() -> GPUTelemetryAccumulator:
    run = make_run_from_cli(
        CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
        )
    )
    mock_pub = Mock()
    mock_pub.publish = AsyncMock()
    return GPUTelemetryAccumulator(
        run=run,
        pub_client=mock_pub,
    )


class TestGPUTelemetryAccumulatorProtocol:
    def test_satisfies_accumulator_protocol(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        assert isinstance(accumulator, AccumulatorProtocol)


class TestProcessRecord:
    @pytest.mark.asyncio
    async def test_process_record_stores_timestamp_and_adds_to_hierarchy(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        record = make_telemetry_record(timestamp_ns=1_000)
        await accumulator.process_record(record)

        assert len(accumulator._timestamps_ns) == 1
        assert accumulator._timestamps_ns[0] == 1_000
        assert len(accumulator._hierarchy.telemetry_source_endpoints) > 0


class TestQueryTimeRange:
    @pytest.mark.asyncio
    async def test_empty(self, accumulator: GPUTelemetryAccumulator) -> None:
        mask = accumulator.query_time_range(0, 10_000)
        assert len(mask) == 0

    @pytest.mark.asyncio
    async def test_single_record_inside(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        await accumulator.process_record(make_telemetry_record(timestamp_ns=5_000))
        mask = accumulator.query_time_range(0, 10_000)
        assert mask.sum() == 1

    @pytest.mark.asyncio
    async def test_single_record_outside(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        await accumulator.process_record(make_telemetry_record(timestamp_ns=15_000))
        mask = accumulator.query_time_range(0, 10_000)
        assert mask.sum() == 0

    @pytest.mark.asyncio
    async def test_boundary_inclusive_start(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        await accumulator.process_record(make_telemetry_record(timestamp_ns=1_000))
        mask = accumulator.query_time_range(1_000, 2_000)
        assert mask.sum() == 1

    @pytest.mark.asyncio
    async def test_boundary_exclusive_end(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        await accumulator.process_record(make_telemetry_record(timestamp_ns=2_000))
        mask = accumulator.query_time_range(1_000, 2_000)
        assert mask.sum() == 0

    @pytest.mark.asyncio
    async def test_multiple_records_filtering(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        timestamps = [100, 200, 300, 400, 500]
        for ts in timestamps:
            await accumulator.process_record(make_telemetry_record(timestamp_ns=ts))

        mask = accumulator.query_time_range(200, 400)
        assert mask.sum() == 2
        np.testing.assert_array_equal(np.where(mask)[0], [1, 2])

    @pytest.mark.asyncio
    async def test_equal_start_end_returns_empty(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        await accumulator.process_record(make_telemetry_record(timestamp_ns=100))
        mask = accumulator.query_time_range(100, 100)
        assert mask.sum() == 0


class TestGpusCounted:
    @pytest.mark.asyncio
    async def test_gpu_read_at_two_addresses_counts_once(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        for url in ("http://localhost:9400/metrics", "http://node1:9400/metrics"):
            for gpu in ("GPU-a", "GPU-b"):
                record = make_telemetry_record(
                    timestamp_ns=5_000, telemetry_source_url=url, gpu_uuid=gpu
                )
                await accumulator.process_record(record)

        assert accumulator.total_power_watts(0, 10_000) == (200.0, 2)

    @pytest.mark.asyncio
    async def test_gpu_counts_from_the_address_that_gives_its_power(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        for port, power_w in ((9400, None), (9401, 100.0)):
            record = make_telemetry_record(timestamp_ns=5_000, telemetry_source_url=f"http://localhost:{port}/metrics", gpu_uuid="GPU-a", nvidia_power_usage=power_w)  # fmt: skip
            await accumulator.process_record(record)

        assert accumulator.total_power_watts(0, 10_000) == (100.0, 1)

    @pytest.mark.asyncio
    async def test_only_the_serving_gpus_count_when_the_run_names_them(
        self, accumulator: GPUTelemetryAccumulator
    ) -> None:
        accumulator.run.cfg.gpu_telemetry.serving_gpus = ["GPU-a"]
        for gpu in ("GPU-a", "GPU-idle"):
            record = make_telemetry_record(timestamp_ns=5_000, gpu_uuid=gpu)
            await accumulator.process_record(record)

        assert accumulator.total_power_watts(0, 10_000) == (100.0, 1)
