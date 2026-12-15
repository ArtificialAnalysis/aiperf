# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.fixture(autouse=True)
def no_margin_before_measuring(monkeypatch: pytest.MonkeyPatch) -> None:
    """These runs last seconds: the scenario's 10 minutes before measuring would leave nothing measured."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")


def command(dataset: Path, url: str, *more: str) -> str:
    return f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {url}
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 60
            --ui none
            {" ".join(more)}
        """


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_whose_engine_metrics_cannot_be_read_sends_nothing(
    cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer, tmp_path: Path
) -> None:
    # The mock server answers at /metrics with series of its own, as a router or Dynamo does.
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)

    result = await cli.run(
        command(dataset, aiperf_mock_server.url), timeout=90.0, assert_success=False
    )

    assert result.exit_code == 1
    assert "needs the serving engine's own metrics" in result.log
    assert "--server-metrics" in result.log
    assert not list(result.artifacts_dir.glob("**/profile_export.jsonl"))


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "invalid_for_it"),
    [
        pytest.param("--server-cannot-report metrics", False, id="declared"),
        pytest.param("--unsafe-override", True, id="overridden"),
    ],
)  # fmt: skip
async def test_run_that_goes_on_without_the_engines_metrics_is_flagged_for_it(
    cli: AIPerfCLI,
    aiperf_mock_server: AIPerfMockServer,
    tmp_path: Path,
    option: str,
    invalid_for_it: bool,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)

    result = await cli.run(
        command(dataset, aiperf_mock_server.url, option), timeout=120.0
    )

    checks = {check.name: check for check in result.json.run_checks}
    assert checks["acceptance_length"].status == "not_reported"
    metadata = result.json.metadata
    reasons = metadata["submission_invalid_reasons"]
    assert ("engine_metrics_not_read" in reasons) is invalid_for_it
    assert metadata["server_cannot_report"] == ([] if invalid_for_it else ["metrics"])
