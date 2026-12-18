# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import re
from pathlib import Path

import aiohttp
import orjson
import pytest
from pytest import approx

from aiperf.metrics.loop_grading import score_export
from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.mark.integration
@pytest.mark.asyncio
async def test_power_in_the_results_is_reproduced_from_the_saved_export(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two exporters, the first given by two addresses, one GPU of each serving, and a user whose pauses are skipped."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, turns=6)
    rows = [orjson.loads(line) for line in dataset.read_bytes().splitlines()]
    for row in rows:
        for turn in row["turns"]:
            turn["delay"] = 5_000
    dataset.write_bytes(b"\n".join(orjson.dumps(row) for row in rows))
    # One worker: each makes up GPUs of its own.
    async with mock_server_factory(workers=1, dcgm_num_gpus=4) as server:
        exporter, other_node = server.dcgm_urls
        by_name = exporter.replace("127.0.0.1", "localhost")
        assert by_name != exporter
        here, there = await _uuids(exporter), await _uuids(other_node)
        serving, left_out = [here[0], there[0]], here[1:] + there[1:]

        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --server-metrics {server.url}/vllm/metrics
                --gpu-telemetry {exporter} {by_name} {other_node}
                --serving-gpus {serving[0]} {serving[1]}
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 1
                --benchmark-duration 60
                --ui none
            """,
            timeout=240.0,
        )

    throughput = result.json.window_throughput
    power = throughput.power
    assert {gpu.gpu_uuid for gpu in power.gpus} == set(serving)
    assert set(power.gpus_left_out) == set(left_out)
    assert throughput.idle_skipped_s > 0
    assert power.energy_j == approx(
        power.window_power_w * throughput.window_s
        + power.idle_power_w * throughput.idle_skipped_s
    )
    checks = {check.name: check.status for check in result.json.run_checks}
    assert checks["power_coverage"] == "ok"
    assert power.tokens_per_second_per_megawatt == approx(
        throughput.tokens_per_second * 1e6 / power.mean_power_w
    )
    # Anyone holding the files gets the same figures.
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    score = score_export(
        requests_file,
        result.json.loop_run,
        telemetry_file=requests_file.with_name("gpu_telemetry_export.jsonl"),
        serving_gpus=serving,
    )
    assert score.window_throughput == throughput
    # The older per-watt figures cover another time and another count of tokens.
    assert getattr(result.json, "nvidia_output_tps_per_watt", None) is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "says"),
    [
        pytest.param("--gpu-telemetry http://127.0.0.1:9/metrics", "no GPU gave a power reading", id="no-exporter"),
        pytest.param("--gpu-telemetry {dcgm} --serving-gpus GPU-on-another-node", "gave no power reading: GPU-on-another-node", id="one-node-not-read"),
        pytest.param("--no-gpu-telemetry", "Leave out --no-gpu-telemetry.", id="switched-off"),
        pytest.param("--no-gpu-telemetry --server-cannot-report power", None, id="declared"),
    ],
)  # fmt: skip
async def test_run_whose_power_cannot_be_read_sends_nothing_unless_declared(
    cli: AIPerfCLI,
    aiperf_mock_server: AIPerfMockServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: str,
    says: str | None,
) -> None:
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")
    # So that an exporter on the machine that runs the tests is not read.
    monkeypatch.setenv("AIPERF_GPU_DEFAULT_DCGM_ENDPOINTS", "http://127.0.0.1:9/metrics")  # fmt: skip
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)
    url = aiperf_mock_server.url

    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {url}
            --server-metrics {url}/vllm/metrics
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 60
            --ui none
            {options.format(dcgm=aiperf_mock_server.dcgm_urls[0])}
        """,
        timeout=120.0,
        assert_success=False,
    )

    if says is not None:
        assert result.exit_code == 1
        assert "needs the power of the GPUs that serve the model" in result.log
        assert says in result.log
        assert not list(result.artifacts_dir.glob("**/profile_export.jsonl"))
    else:
        checks = {check.name: check for check in result.json.run_checks}
        assert result.exit_code == 0
        assert checks["power_coverage"].status == "not_reported"
        assert "Declared with --server-cannot-report." in checks["power_coverage"].detail  # fmt: skip
        assert result.json.metadata["server_cannot_report"] == ["power"]


async def _uuids(exporter: str) -> list[str]:
    async with aiohttp.ClientSession() as session, session.get(exporter) as response:
        return sorted(set(re.findall(r'UUID="([^"]+)"', await response.text())))
