# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from aiperf.metrics.loop_grading import score_export
from aiperf.metrics.loop_scoring import read_request_rows
from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.fixture(autouse=True)
def no_margin_before_measuring(monkeypatch: pytest.MonkeyPatch) -> None:
    """These runs last seconds: the scenario's 10 minutes before measuring would leave nothing measured."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pooled_speed_in_the_results_is_reproduced_from_the_saved_export(
    cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, turns=6, first_turns_reach_cap=True)

    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {aiperf_mock_server.url}
            --server-metrics {aiperf_mock_server.url}/vllm/metrics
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
    assert score.request_figures == result.json.request_figures is not None
    assert score.request_figures.requests == pooled.all_traffic.requests
    assert score.server_silence == result.json.server_silence is not None
    # The run records how many requests it wrote, so a file cut short later can be told.
    assert result.json.request_rows == score.request_rows > 0
    # Throughput and pooled speed on all traffic count the same output tokens.
    assert score.window_throughput.output_tokens == pooled.all_traffic.output_tokens
    assert score.window_throughput.input_tokens > 0
    # Every check but the one read from the server's metrics is graded from the per-request file.
    graded = [c for c in result.json.run_checks if c.name != "acceptance_length"]
    assert graded == score.checks
    assert result.json.run_checks_slice_requests == score.checks_slice_requests
    assert {c.name for c in score.checks_slice_requests} < {
        c.name for c in score.checks
    }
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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_per_request_file_gives_the_grading_every_field_it_reads(
    cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer, tmp_path: Path
) -> None:
    """The figures and checks are worked out from the per-request file alone, by the run and by anyone who holds
    the file later. A field that stopped being written would read as missing on both sides, and they would still
    agree: so this names each field the grading reads, on the rows of a real run."""
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, turns=6)
    # A recording states each turn's prompt and reply token counts.
    recorded = [orjson.loads(line) for line in dataset.read_bytes().splitlines()]
    for session in recorded:
        for turn in session["turns"]:
            turn |= {"input_tokens": 8, "output_tokens": 16}
    dataset.write_bytes(b"\n".join(orjson.dumps(session) for session in recorded))

    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {aiperf_mock_server.url}
            --server-metrics {aiperf_mock_server.url}/vllm/metrics
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 60
            --ui none
        """,
        timeout=120.0,
    )

    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    replies = [row for row in read_request_rows(requests_file) if not row.failed]
    assert len(replies) == result.json.request_rows > 0
    read_by_the_grading = (
        "lane",
        "request_id",
        "first_token_ns",
        "content_end_ns",
        "prompt_tokens",
        "max_tokens",
        "finish_reason",
        "recorded_input",
        "recorded_output",
    )
    left_out = {
        name for row in replies for name in read_by_the_grading if getattr(row, name) is None
    }  # fmt: skip
    assert left_out == set()
    assert all(row.replied and row.output_tokens > 0 for row in replies)
    # Both kinds of request are told apart: those in a user's slice, and those sent for load.
    assert {row.measured for row in replies} == {True, False}
