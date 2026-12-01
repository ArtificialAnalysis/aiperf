# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from pytest import param
from rich.console import Console

from aiperf.common.enums import GenericMetricUnit
from aiperf.common.models import MetricResult, ProfileResults
from aiperf.exporters.console_submission_exporter import ConsoleSubmissionExporter
from aiperf.exporters.exporter_config import ExporterConfig

RUN_HASH = "a" * 64
OFFICIAL_HASH = "b" * 64


def _count(tag: str, avg: float) -> MetricResult:
    return MetricResult(
        tag=tag, header=tag, unit=GenericMetricUnit.REQUESTS, avg=avg, count=1
    )


def _results(
    was_cancelled: bool = False,
    error_request_count: float = 0.0,
    context_overflow_count: float = 0.0,
) -> ProfileResults:
    records = [_count("request_count", 1000.0)]
    if error_request_count:
        records.append(_count("error_request_count", error_request_count))
    if context_overflow_count:
        records.append(_count("context_overflow_count", context_overflow_count))
    return ProfileResults(
        records=records,
        completed=1000,
        start_ns=1,
        end_ns=2,
        was_cancelled=was_cancelled,
    )


def _exporter_config(
    scenario: str | None,
    expected: str | None,
    match: bool | None,
    was_cancelled: bool = False,
    scenario_reasons: tuple[str, ...] = (),
    **results: object,
) -> ExporterConfig:
    outcome = SimpleNamespace(
        submission_valid=not scenario_reasons,
        submission_invalid_reasons=list(scenario_reasons),
        violations=[SimpleNamespace(flag="--osl")] if scenario_reasons else [],
    )
    run = SimpleNamespace(
        artifact_dir=Path("artifacts/run"),
        resolved=SimpleNamespace(
            scenario_outcome=outcome if scenario else None,
            final_config_sha256=RUN_HASH,
            final_config_match=match,
        ),
    )
    cfg = SimpleNamespace(scenario=scenario, expected_final_config_sha256=expected)
    return ExporterConfig(
        results=_results(was_cancelled, **results),
        cfg=cfg,
        telemetry_results=None,
        run=run,
    )


async def _render(config: ExporterConfig) -> str:
    console = Console(file=StringIO(), width=200, force_terminal=False)
    await ConsoleSubmissionExporter(config).export(console)
    return console.file.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expected, match, verdict, detail",
    [
        param(RUN_HASH, True, "Valid submission", RUN_HASH, id="match"),
        param(OFFICIAL_HASH, False, "Not a submission: final_config_mismatch", "differs from the official config", id="mismatch"),
        param(None, None, "Not a submission: final_config_unverified", "not set in the config", id="no_official_hash"),
    ],
)  # fmt: skip
async def test_console_submission_exporter_agentperf_v2_shows_verdict(
    expected: str | None, match: bool | None, verdict: str, detail: str
) -> None:
    output = await _render(_exporter_config("agentperf-v2", expected, match))

    assert "Submission check (agentperf-v2)" in output
    assert verdict in output
    assert detail in output


@pytest.mark.asyncio
async def test_console_submission_exporter_cancelled_run_is_not_a_submission() -> None:
    output = await _render(
        _exporter_config("agentperf-v2", RUN_HASH, True, was_cancelled=True)
    )

    assert "Not a submission: run_cancelled" in output


@pytest.mark.asyncio
async def test_console_submission_exporter_without_scenario_prints_nothing() -> None:
    assert await _render(_exporter_config(None, None, None)) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overflows, verdict",
    [
        param(10.0, "Valid submission", id="overflows_at_env_limit"),
        param(11.0, "Not a submission: context_overflow_rate_exceeded", id="overflows_above_env_limit"),
    ],
)  # fmt: skip
async def test_console_submission_exporter_overflow_rate(
    overflows: float, verdict: str
) -> None:
    output = await _render(
        _exporter_config(
            "agentperf-v2",
            RUN_HASH,
            True,
            error_request_count=overflows,
            context_overflow_count=overflows,
        )
    )

    assert verdict in output


@pytest.mark.asyncio
async def test_console_submission_exporter_lists_scenario_rule_breaks() -> None:
    output = await _render(
        _exporter_config(
            "agentperf-v2",
            RUN_HASH,
            True,
            scenario_reasons=("scenario_rules_violated",),
        )
    )

    assert "Not a submission: scenario_rules_violated" in output
    assert "Settings that break the scenario rules: --osl" in output
