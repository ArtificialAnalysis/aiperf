# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from aiperf.common.constants import IS_WINDOWS
from tests.harness.utils import AIPerfCLI
from tests.integration.conftest import AIPerfSignalCLI


@pytest.fixture(autouse=True)
def no_margin_before_measuring(monkeypatch: pytest.MonkeyPatch) -> None:
    """These runs last seconds: the scenario's 10 minutes before measuring would leave nothing measured."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")


def write_loop_dataset(
    path: Path, sessions: int = 4, turns: int = 3, first_turns_reach_cap: bool = False
) -> None:
    """Sessions laid end to end on one timeline, two seconds per turn.

    The mock server picks each reply's length from its prompt, which differs from run to run, so whether any
    reply reaches its cap is chance. ``first_turns_reach_cap`` asks for at least the cap on each session's first.
    """
    reach_cap = {"extra": {"min_tokens": 16}} if first_turns_reach_cap else {}
    lines = [
        orjson.dumps(
            {
                "session_id": f"session-{s}",
                "turns": [
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": f"turn {s}.{t}"}],
                        "max_tokens": 16,
                        "delay": 100,
                        "timestamp": 2000 * (s * turns + t),
                    }
                    | (reach_cap if t == 0 else {})
                    for t in range(turns)
                ],
            }
        )
        for s in range(sessions)
    ]
    path.write_bytes(b"\n".join(lines) + b"\n")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_first_reply_cap_writes_invalid_result_with_reason(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "2")

    # First tokens take 30 s, so no first reply is back at the 2 s cap.
    async with mock_server_factory(ttft=30_000, workers=1) as server:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --server-metrics {server.url}/vllm/metrics
                --server-cannot-report power
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration 60
                --ui none
            """,
            timeout=120.0,
            assert_success=False,
        )

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "first_reply_cap"
    assert result.json.metadata["submission_valid"] is False
    reasons = result.json.metadata["submission_invalid_reasons"]
    assert "run_stopped:first_reply_cap" in reasons
    # A file of the user's own has no model settings, which is a reason too.
    assert "model_settings_missing" in reasons
    # And so is the limit on the start, changed from the scenario's.
    assert "changed_setting:AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS" in reasons
    # The limit was set through the environment, which the command does not show: the results name it.
    assert result.json.metadata["changed_settings"][
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS"
    ] == {"value": 2.0, "default": 1800}
    printed = " ".join(result.stdout.split())
    assert "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS=2.0 (default 1800.0)" in printed


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dead_server_stops_run_and_writes_invalid_result_with_reason(
    cli: AIPerfCLI, mock_server_factory, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, turns=12)

    # Every request fails, as from a server that has died.
    async with mock_server_factory(fast=True, error_rate=100, workers=1) as server:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --server-metrics {server.url}/vllm/metrics
                --server-cannot-report power
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration 60
                --ui none
            """,
            timeout=120.0,
            assert_success=False,
        )

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "dead_server"
    assert (
        "run_stopped:dead_server" in result.json.metadata["submission_invalid_reasons"]
    )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(IS_WINDOWS, reason="No SIGINT on Windows.")
async def test_run_interrupted_before_measuring_says_on_screen_that_it_is_invalid(
    signal_cli: AIPerfSignalCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=60)
    # As the scenario sets it: measuring would start 10 minutes after the first replies.
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "600")

    # The interrupt finds a request in flight for each user.
    async with mock_server_factory(ttft=1_000, workers=1) as server:
        result = await signal_cli.run_with_sigint(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --server-metrics {server.url}/vllm/metrics
                --server-cannot-report power
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration 120
                --ui none
            """,
            sigint_delay=3.5,
            wait_for_profiling=True,
        )

    assert "run_cancelled" in result.json.metadata["submission_invalid_reasons"]
    console = next(result.artifacts_dir.glob("**/profile_export_console.txt"))
    printed = " ".join(console.read_text().split())
    assert "The run was interrupted, which makes it invalid." in printed
    assert "Measuring had not started, so there is no speed." in printed
