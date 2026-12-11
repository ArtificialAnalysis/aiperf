# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from aiperf.metrics.loop_grading import score_export
from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pooled_speed_in_the_results_is_reproduced_from_the_saved_export(
    cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, turns=6)

    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {aiperf_mock_server.url}
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 60
            --ui none
        """,
        timeout=120.0,
    )

    pooled = result.json.pooled_speed
    assert pooled.slice_requests.tokens_per_second > 0
    assert pooled.all_traffic.tokens_per_second > 0
    assert [agent.lane for agent in pooled.agents] == [0, 1]
    # Anyone holding the two exported files gets the same figures.
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    score = score_export(requests_file, result.json.loop_run)
    assert score.pooled_speed == pooled
    assert score.first_token_waits == result.json.first_token_waits
    assert score.window_throughput == result.json.window_throughput
    # The run records how many requests it wrote, so a file cut short later can be told.
    assert result.json.request_rows == score.request_rows > 0
    # Throughput and pooled speed on all traffic count the same output tokens.
    assert score.window_throughput.output_tokens == pooled.all_traffic.output_tokens
    assert score.window_throughput.input_tokens > 0
    # Every check but the one read from the server's metrics is graded from the per-request file.
    graded = [c for c in result.json.run_checks if c.name != "acceptance_length"]
    assert graded == score.checks
    assert result.json.run_checks_all_traffic == score.checks_all_traffic
    assert {c.name for c in score.checks_all_traffic} < {c.name for c in score.checks}
    # The looping check reads each capped reply's compression from the file, so it must be there.
    rows = [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]
    capped = [
        row["metrics"]
        for row in rows
        if row.get("metrics", {}).get("output_sequence_length", {}).get("value", 0)
        >= row["metadata"]["reply_end"]["max_tokens"]
    ]
    assert capped
    assert all("capped_reply_compression" in metrics for metrics in capped)
