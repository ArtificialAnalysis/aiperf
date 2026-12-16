# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest
from pytest import approx

from aiperf.metrics.loop_grading import score_export
from tests.harness.utils import AIPerfCLI
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.mark.integration
@pytest.mark.asyncio
async def test_power_in_the_results_is_reproduced_from_the_saved_export(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One exporter, given by two addresses, and a user whose pauses are skipped."""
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
        exporter = server.dcgm_urls[0]
        by_name = exporter.replace("127.0.0.1", "localhost")
        assert by_name != exporter

        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --server-metrics {server.url}/vllm/metrics
                --gpu-telemetry {exporter} {by_name}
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
    assert [gpu.gpu_index for gpu in power.gpus] == [0, 1, 2, 3]
    assert throughput.idle_skipped_s > 0
    assert power.energy_j == approx(
        power.window_power_w * throughput.window_s
        + power.idle_power_w * throughput.idle_skipped_s
    )
    assert power.tokens_per_second_per_megawatt == approx(
        throughput.tokens_per_second * 1e6 / power.mean_power_w
    )
    # Anyone holding the files gets the same figures.
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    score = score_export(
        requests_file,
        result.json.loop_run,
        telemetry_file=requests_file.with_name("gpu_telemetry_export.jsonl"),
    )
    assert score.window_throughput == throughput
    # The older per-watt figures cover another time and another count of tokens.
    assert getattr(result.json, "nvidia_output_tps_per_watt", None) is None
