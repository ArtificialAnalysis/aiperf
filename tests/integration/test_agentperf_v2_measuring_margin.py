# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from aiperf.metrics.loop_scoring import read_request_rows
from tests.harness.utils import AIPerfCLI
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset

# A timer can fire a little early against the wall clock: 0.4 ms on a CI machine.
MARGIN_NS = 2_000_000_000 - 50_000_000


def command(dataset: Path, url: str) -> str:
    return f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {url}
            --server-metrics {url}/vllm/metrics
            --server-cannot-report power
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 120
            --ui none
        """


@pytest.fixture(autouse=True)
def two_second_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scenario waits 10 minutes; 2 seconds shows the same on a run of seconds."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "2")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_requests_sent_in_the_margin_after_the_first_replies_are_not_measured(
    cli: AIPerfCLI, mock_server_factory, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=20)

    # Each reply takes over 0.15 s, so each user's 40 turns outlast the margin.
    async with mock_server_factory(ttft=150, workers=1) as server:
        result = await cli.run(command(dataset, server.url), timeout=180.0)

    loop_run = result.json.loop_run
    assert loop_run.window.start_ns - loop_run.first_replies_ns >= MARGIN_NS
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    rows = list(read_request_rows(requests_file))
    in_margin = [
        row
        for row in rows
        if loop_run.first_replies_ns <= row.start_ns < loop_run.window.start_ns
    ]
    assert in_margin
    assert not any(row.measured for row in in_margin)
    assert any(row.measured for row in rows)
    # Each lane's first request, and what it sent of its slice in the margin.
    assert sum(loop_run.slice_turns_before_measuring) > loop_run.lanes
    assert result.json.pooled_speed.all_traffic.tokens_per_second > 0
    # A run that changes the margin is not a valid submission.
    reasons = result.json.metadata["submission_invalid_reasons"]
    assert "changed_setting:AIPERF_LOOP_MEASURE_MARGIN_SECONDS" in reasons


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_whose_slices_all_end_in_the_margin_writes_an_invalid_result_with_the_reason(
    cli: AIPerfCLI, mock_server_factory, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)

    # Replies come at once, so both users finish their slices well inside the margin.
    async with mock_server_factory(fast=True, workers=1) as server:
        result = await cli.run(
            command(dataset, server.url), timeout=120.0, assert_success=False
        )

    assert result.json.run_stop.reason == "nothing_measured"
    assert result.json.loop_run.window is None
    assert result.json.metadata["submission_valid"] is False
    reasons = result.json.metadata["submission_invalid_reasons"]
    assert "run_stopped:nothing_measured" in reasons
