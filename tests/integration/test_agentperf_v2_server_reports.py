# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from tests.harness.utils import AIPerfCLI, AIPerfMockServer
from tests.integration.test_agentperf_v2_length_refusal import (
    server_with_a_short_context,
)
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
@pytest.mark.parametrize(
    ("options", "says"),
    [
        # The mock server answers at /metrics with series of its own, as a router or Dynamo does.
        pytest.param("", "no address gave a metric of the engine itself", id="a-front-ends-metrics"),
        pytest.param("--no-server-metrics", "switched off. Leave out --no-server-metrics.", id="switched-off"),
        pytest.param("--server-metrics {url}/vllm/metrics http://127.0.0.1:9", "http://127.0.0.1:9/metrics gave no metrics", id="one-of-two-servers-is-down"),
    ],
)  # fmt: skip
async def test_run_whose_engine_metrics_cannot_be_read_sends_nothing(
    cli: AIPerfCLI,
    aiperf_mock_server: AIPerfMockServer,
    tmp_path: Path,
    options: str,
    says: str,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)
    url = aiperf_mock_server.url

    result = await cli.run(
        command(dataset, url, options.format(url=url)),
        timeout=90.0,
        assert_success=False,
    )

    assert result.exit_code == 1
    assert "needs the serving engine's own metrics" in result.log
    assert says in result.log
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


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [False, True])
async def test_run_whose_server_reports_no_cached_tokens_ends_when_measuring_is_due(
    cli: AIPerfCLI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declared: bool,
) -> None:
    # The scenario waits 10 minutes; in 3 seconds each user has some 30 replies from this server.
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "3")
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=60)
    cannot = "metrics cached_tokens" if declared else "metrics"

    # This server's usage block has no cached tokens, as vLLM's has none without --enable-prompt-tokens-details.
    async with server_with_a_short_context(too_long=(), reply_after_s=0.1) as url:
        result = await cli.run(
            command(dataset, url, f"--server-cannot-report {cannot}"),
            timeout=120.0,
            assert_success=False,
        )

    stop = result.json.run_stop
    if declared:
        assert stop is None
        checks = {check.name: check for check in result.json.run_checks}
        assert checks["cache_misses"].status == "not_reported"
        # The usage block as it was sent, on a first reply and on one that follows on, for each record processor.
        requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
        metadata = [orjson.loads(line)["metadata"] for line in requests_file.read_bytes().splitlines()]  # fmt: skip
        samples = [m["usage_sample"] for m in metadata if m.get("usage_sample")]
        processors = {m["record_processor_id"] for m in metadata}
        assert len(processors) < len(samples) <= 2 * len(processors)
        assert samples[0] == {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}  # fmt: skip
    else:
        assert stop.reason == "cached_tokens_not_reported"
        assert "--server-cannot-report metrics cached_tokens" in stop.detail
        assert result.json.loop_run.window is None
        reasons = result.json.metadata["submission_invalid_reasons"]
        assert "run_stopped:cached_tokens_not_reported" in reasons


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_on_tensorrt_llm_whose_metrics_are_on_its_other_page_starts(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)
    page = b"# TYPE trtllm_request_success_total counter\ntrtllm_request_success_total 1.0\n"
    pages = {"/metrics": lambda _: b'[{"iter": 1}]', "/prometheus/metrics": lambda _: page}  # fmt: skip

    async with server_with_a_short_context((), pages) as url:
        result = await cli.run(command(dataset, url), timeout=120.0)

    checks = {check.name: check for check in result.json.run_checks}
    assert checks["acceptance_length"].status == "not_applicable"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_with_no_scenario_is_not_stopped_by_a_metrics_page_that_is_no_text(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    async with server_with_a_short_context((), {"/metrics": lambda _: b"\xff\xfe\x00"}) as url:  # fmt: skip
        result = await cli.run(
            f"""
            aiperf profile
                --model test-model
                --url {url}
                --endpoint-type chat
                --streaming
                --tokenizer builtin
                --request-count 4
                --concurrency 2
                --ui none
            """,
            timeout=90.0,
        )

    assert result.exit_code == 0
