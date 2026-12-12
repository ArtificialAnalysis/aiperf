# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
from pytest import param

from aiperf.common.scenario.registry import SCENARIOS
from aiperf.config.flags._converter_profiling import build_profiling
from aiperf.config.flags.cli_config import CLIConfig

DAG_FILE = Path(__file__).parents[2] / "fixtures" / "dag" / "small.dag.jsonl"
SCENARIOS_WITH_DEFAULT_DURATION = [
    param(name, id=name)
    for name, spec in SCENARIOS.items()
    if spec.default_benchmark_duration_seconds
]


def make_cli(**flags) -> CLIConfig:
    return CLIConfig(
        url="http://localhost:8000/test", model_names=["test-model"], **flags
    )


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_scenario_without_stop_condition_runs_for_scenario_duration(
    scenario: str,
) -> None:
    prof = build_profiling(make_cli(scenario=scenario, concurrency=16))

    assert prof["duration"] == SCENARIOS[scenario].default_benchmark_duration_seconds
    assert prof.get("requests") is None


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_scenario_duration_waits_for_requests_in_flight_at_its_end(
    scenario: str,
) -> None:
    prof = build_profiling(make_cli(scenario=scenario, concurrency=16))

    assert prof["grace_period"] == 30.0


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_scenario_duration_takes_a_grace_period_passed_alone(
    scenario: str,
) -> None:
    prof = build_profiling(
        make_cli(scenario=scenario, concurrency=16, benchmark_grace_period=600)
    )

    assert prof["duration"] == SCENARIOS[scenario].default_benchmark_duration_seconds
    assert prof["grace_period"] == 600


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_grace_period_with_a_request_count_and_no_duration_is_refused(
    scenario: str,
) -> None:
    # The request count stands in for the scenario's duration, so there is no duration for the grace period.
    with pytest.raises(ValueError, match="requires --benchmark-duration"):
        build_profiling(
            make_cli(
                scenario=scenario,
                concurrency=16,
                request_count=10,
                benchmark_grace_period=600,
            )
        )


def test_build_profiling_grace_period_with_no_duration_and_no_scenario_is_refused() -> (
    None
):
    with pytest.raises(ValueError, match="requires --benchmark-duration"):
        build_profiling(make_cli(concurrency=16, benchmark_grace_period=600))


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_scenario_with_own_dag_file_runs_for_scenario_duration(
    scenario: str,
) -> None:
    prof = build_profiling(
        make_cli(
            scenario=scenario,
            concurrency=16,
            input_file=DAG_FILE,
            custom_dataset_type="dag_jsonl",
        )
    )

    assert prof["duration"] == SCENARIOS[scenario].default_benchmark_duration_seconds
    assert prof.get("sessions") is None


@pytest.mark.parametrize("scenario", SCENARIOS_WITH_DEFAULT_DURATION)
def test_build_profiling_scenario_with_request_count_keeps_it(scenario: str) -> None:
    prof = build_profiling(
        make_cli(scenario=scenario, concurrency=16, request_count=20)
    )

    assert prof["requests"] == 20
    assert prof.get("duration") is None


def test_build_profiling_no_scenario_without_stop_condition_sends_ten_requests() -> (
    None
):
    prof = build_profiling(make_cli(concurrency=16))

    assert prof["requests"] == 10
    assert prof.get("duration") is None
