# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for GPU telemetry CLI conversion validation.

Ports v1 ``_parse_gpu_telemetry_config`` behaviors that initially
weren't ported into ``build_gpu_telemetry``:

1. ``--no-gpu-telemetry`` + ``--gpu-telemetry`` mutex (error, not silently
   honoring the suppression).
2. ``.csv`` metrics-file existence check at convert time.
3. Warning when a local collector (e.g. nvml) is paired with non-localhost
   server URLs — the local agent only sees the local machine's GPUs.
"""

from __future__ import annotations

import logging

import pytest

from aiperf.config.flags._converter_telemetry import (
    _is_localhost_url,
    build_gpu_telemetry,
)
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.gpu_telemetry import GpuTelemetryConfig


def _make_cli(**overrides) -> CLIConfig:
    base = {
        "url": "http://localhost:8000/test",
        "model_names": ["test-model"],
    }
    base.update(overrides)
    return CLIConfig(**base)


class TestNoGpuTelemetryMutex:
    def test_both_flags_together_raises(self):
        cli = _make_cli(no_gpu_telemetry=True, gpu_telemetry=["dashboard"])
        with pytest.raises(
            ValueError, match="Cannot use both --no-gpu-telemetry and --gpu-telemetry"
        ):
            build_gpu_telemetry(cli)

    def test_no_gpu_telemetry_alone_disables(self):
        cli = _make_cli(no_gpu_telemetry=True)
        assert build_gpu_telemetry(cli) == {"enabled": False}

    def test_gpu_telemetry_alone_enables(self):
        cli = _make_cli(gpu_telemetry=["dashboard"])
        out = build_gpu_telemetry(cli)
        assert out["enabled"] is True


class TestCsvMetricsFileExistence:
    def test_missing_csv_raises_at_convert_time(self, tmp_path):
        missing = tmp_path / "does_not_exist.csv"
        cli = _make_cli(gpu_telemetry=[str(missing)])
        with pytest.raises(ValueError, match="GPU metrics file not found"):
            build_gpu_telemetry(cli)

    def test_existing_csv_is_accepted(self, tmp_path):
        csv = tmp_path / "metrics.csv"
        csv.write_text("dcgm_field,metric_name\n9001,gpu_utilization\n")
        cli = _make_cli(gpu_telemetry=[str(csv)])
        out = build_gpu_telemetry(cli)
        assert out["metrics_file"] == csv


class TestIsLocalhostUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "https://localhost",
            "localhost:8000",
            "::1:8000",
            "[::1]:8000",
            "http://[::1]:8000",
        ],
    )
    def test_recognizes_localhost(self, url):
        assert _is_localhost_url(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.com:8000",
            "http://10.0.0.5:8000",
            "https://server.internal:9000",
        ],
    )
    def test_rejects_non_localhost(self, url):
        assert _is_localhost_url(url) is False


class TestLocalCollectorWithRemoteUrlsWarning:
    def test_warns_when_local_collector_used_with_remote_url(
        self, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(
            logging.WARNING, logger="aiperf.config.flags._converter_telemetry"
        )
        cli = _make_cli(urls=["http://remote-server:8000"], gpu_telemetry=["pynvml"])
        build_gpu_telemetry(cli)
        assert "non-localhost" in caplog.text.lower()
        assert "pynvml" in caplog.text.lower()

    def test_does_not_warn_when_local_collector_used_with_localhost(
        self, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(
            logging.WARNING, logger="aiperf.config.flags._converter_telemetry"
        )
        cli = _make_cli(urls=["http://localhost:8000"], gpu_telemetry=["pynvml"])
        build_gpu_telemetry(cli)
        assert "non-localhost" not in caplog.text.lower()

    def test_does_not_warn_for_dcgm_collector_with_remote_url(
        self, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(
            logging.WARNING, logger="aiperf.config.flags._converter_telemetry"
        )
        cli = _make_cli(
            urls=["http://remote-server:8000"],
            gpu_telemetry=["http://remote-server:9400/metrics"],
        )
        build_gpu_telemetry(cli)
        assert "non-localhost" not in caplog.text.lower()


class TestServingGpus:
    def test_uuids_and_files_of_uuids_make_one_list(self, tmp_path):
        nodes = tmp_path / "gpus.txt"
        nodes.write_text("GPU-b\n\nGPU-a\n")
        cli = _make_cli(serving_gpus=["GPU-a", str(nodes)])

        config = GpuTelemetryConfig(**build_gpu_telemetry(cli))

        assert config.serving_gpus == ["GPU-a", "GPU-b"]

    def test_given_with_exporters_keeps_both(self):
        cli = _make_cli(serving_gpus=["GPU-a"], gpu_telemetry=["node1:9400"])

        config = GpuTelemetryConfig(**build_gpu_telemetry(cli))

        assert (config.urls, config.serving_gpus) == (["http://node1:9400"], ["GPU-a"])

    @pytest.mark.parametrize("name", ["nodes/gpus.txt", "gpu.txt", "gpus"])
    def test_file_that_is_not_there_raises(self, name):
        with pytest.raises(ValueError, match="there is no such file"):
            GpuTelemetryConfig(serving_gpus=[name])

    def test_file_with_a_line_that_is_no_uuid_names_it(self, tmp_path):
        nodes = tmp_path / "gpus.txt"
        nodes.write_text("gpu_uuid\nGPU-a\n")

        with pytest.raises(ValueError, match="'gpu_uuid' is not a GPU's UUID, in"):
            GpuTelemetryConfig(serving_gpus=[str(nodes)])

    def test_empty_file_raises(self, tmp_path):
        nodes = tmp_path / "gpus.txt"
        nodes.write_text("\n")

        with pytest.raises(ValueError, match="lists no GPUs"):
            GpuTelemetryConfig(serving_gpus=[str(nodes)])

    @pytest.mark.parametrize(
        "uuid",
        [
            "GPU-00000000-aaaa-bbbb-cccc-000000000001",
            "a2ff75a1-0000-1000-80d3-5a1b2c3d4e5f",
            "node1.example.com:9400-gpu-3",
        ],
        ids=["nvidia", "amd", "named-by-aiperf"],
    )
    def test_every_kind_of_uuid_is_taken(self, uuid):
        assert GpuTelemetryConfig(serving_gpus=[uuid]).serving_gpus == [uuid]

    def test_with_no_gpu_telemetry_raises(self):
        with pytest.raises(ValueError, match="Cannot use --serving-gpus"):
            build_gpu_telemetry(_make_cli(serving_gpus=["GPU-a"], no_gpu_telemetry=True))  # fmt: skip
