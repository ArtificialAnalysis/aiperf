# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the aggregate run-metadata helpers."""

import pytest
from pytest import param

from aiperf.common import environment as environment_module
from aiperf.common.scenario import get_scenario
from aiperf.exporters.aggregate import aggregate_base_exporter
from aiperf.exporters.aggregate.aggregate_base_exporter import (
    CONTEXT_OVERFLOW_REASON,
    ERROR_RATE_REASON,
    FINAL_CONFIG_MISMATCH_REASON,
    FINAL_CONFIG_UNVERIFIED_REASON,
    RUN_CANCELLED_REASON,
    SLICES_UNFINISHED_REASON,
    _build_run_metadata_dict,
    compute_submission_outcome,
    runtime_response_counts,
)


def test_submission_valid_omitted_when_scenario_unset() -> None:
    md = _build_run_metadata_dict(scenario_name=None, submission_valid=None)
    assert "submission_valid" not in md
    assert md == {}


def test_submission_valid_true_when_scenario_set_and_clean() -> None:
    md = _build_run_metadata_dict(
        scenario_name="inferencex-agentx-mvp", submission_valid=True
    )
    assert md["submission_valid"] is True
    assert md["scenario"] == "inferencex-agentx-mvp"
    assert "submission_invalid_reasons" not in md


def test_submission_valid_false_with_reason() -> None:
    md = _build_run_metadata_dict(
        scenario_name="inferencex-agentx-mvp",
        submission_valid=False,
        submission_invalid_reasons=[
            "unsafe_override",
            "context_overflow_rate_exceeded",
        ],
    )
    assert md["submission_valid"] is False
    assert "unsafe_override" in md["submission_invalid_reasons"]
    assert "context_overflow_rate_exceeded" in md["submission_invalid_reasons"]


@pytest.mark.parametrize(
    "scenario_name, validator_submission_valid, was_cancelled, expected_valid, expected_reasons",
    [
        param(
            "inferencex-agentx-mvp",
            True,
            True,
            False,
            [RUN_CANCELLED_REASON],
            id="cancelled_flips_false",
        ),
        param(
            "inferencex-agentx-mvp",
            True,
            False,
            True,
            [],
            id="not_cancelled_keeps_true",
        ),
        param(None, None, True, None, [], id="cancelled_without_scenario_omits"),
    ],
)  # fmt: skip
def test_cancellation_submission_outcome(
    scenario_name,
    validator_submission_valid,
    was_cancelled,
    expected_valid,
    expected_reasons,
) -> None:
    valid, reasons = compute_submission_outcome(
        scenario_name=scenario_name,
        validator_submission_valid=validator_submission_valid,
        was_cancelled=was_cancelled,
    )
    assert valid is expected_valid
    assert reasons == expected_reasons


def test_cancelled_run_appends_reason_to_existing_reasons() -> None:
    # 11 / 500 = 2.2% overflow rate already flips submission_valid;
    # cancellation adds its own reason exactly once.
    valid, reasons = compute_submission_outcome(
        scenario_name="inferencex-agentx-mvp",
        validator_submission_valid=False,
        validator_reasons=["unsafe_override"],
        total_responses=500,
        context_overflow_count=11,
        was_cancelled=True,
    )
    assert valid is False
    assert reasons == ["unsafe_override", CONTEXT_OVERFLOW_REASON, RUN_CANCELLED_REASON]


def test_overflow_rate_boundary_without_double_count() -> None:
    """101 overflows / 10_000 responses must flip submission_valid (regression against double-counting overflows into the denominator)."""
    valid, reasons = compute_submission_outcome(
        scenario_name="inferencex-agentx-mvp",
        validator_submission_valid=True,
        total_responses=10_000,
        context_overflow_count=101,
    )
    assert valid is False
    assert reasons == [CONTEXT_OVERFLOW_REASON]

    # The double-counted denominator incorrectly accepted this run.
    valid_inflated, reasons_inflated = compute_submission_outcome(
        scenario_name="inferencex-agentx-mvp",
        validator_submission_valid=True,
        total_responses=10_101,
        context_overflow_count=101,
    )
    assert valid_inflated is True
    assert reasons_inflated == []


@pytest.mark.parametrize(
    "required, final_config_match, expected_valid, expected_reasons",
    [
        param(True, True, True, [], id="required_match_valid"),
        param(True, False, False, [FINAL_CONFIG_MISMATCH_REASON], id="required_mismatch"),
        param(True, None, False, [FINAL_CONFIG_UNVERIFIED_REASON], id="required_no_expected_hash"),
        param(False, False, True, [], id="not_required_mismatch_ignored"),
        param(False, None, True, [], id="not_required_unset_ignored"),
    ],
)  # fmt: skip
def test_compute_submission_outcome_final_config_match(
    required: bool,
    final_config_match: bool | None,
    expected_valid: bool,
    expected_reasons: list[str],
) -> None:
    valid, reasons = compute_submission_outcome(
        scenario_name="agentperf-v2",
        validator_submission_valid=True,
        require_final_config_match=required,
        final_config_match=final_config_match,
    )
    assert valid is expected_valid
    assert reasons == expected_reasons


def test_agentperf_v2_scenario_requires_final_config_match() -> None:
    assert get_scenario("agentperf-v2").require_final_config_match is True
    assert get_scenario("inferencex-agentx-mvp").require_final_config_match is False


@pytest.mark.parametrize(
    "changes, expected_reasons",
    [
        param({}, [], id="clean"),
        param({"context_overflow_count": 100}, [], id="overflow_at_env_limit"),
        param({"context_overflow_count": 101}, [CONTEXT_OVERFLOW_REASON], id="overflow_above_env_limit"),
        param({"final_config_match": False}, [FINAL_CONFIG_MISMATCH_REASON], id="mismatch"),
        param({"was_cancelled": True}, [RUN_CANCELLED_REASON], id="cancelled"),
        param({"error_count": 10}, [], id="errors_at_env_limit"),
        param({"error_count": 11}, [ERROR_RATE_REASON], id="errors_above_env_limit"),
        param({"unfinished_slices": 0}, [], id="all_slices_finished"),
        param({"unfinished_slices": 1}, [SLICES_UNFINISHED_REASON], id="slice_unfinished"),
        param({"final_config_match": None}, [FINAL_CONFIG_UNVERIFIED_REASON], id="unverified"),
    ],
)  # fmt: skip
def test_compute_submission_outcome_agentperf_v2(
    changes: dict, expected_reasons: list[str]
) -> None:
    clean = {
        "scenario_name": "agentperf-v2",
        "validator_submission_valid": True,
        "require_final_config_match": True,
        "final_config_match": True,
        "total_responses": 10_000,
    }
    valid, reasons = compute_submission_outcome(**{**clean, **changes})
    assert valid is (not expected_reasons)
    assert reasons == expected_reasons


@pytest.mark.parametrize(
    "counts, expected",
    [
        param((100, 5, 0, 3), (105, 3, 2), id="metric_overflows_inside_errors"),
        param((100, 0, 4, 4), (104, 4, 0), id="skip_path_overflows_add_to_total"),
        param((100, 7, 2, 5), (109, 5, 4), id="both_paths"),
        param((100, 9, 0, 0), (109, 0, 9), id="errors_without_overflows"),
    ],
)  # fmt: skip
def test_runtime_response_counts_overflow_paths_counted_once(
    counts: tuple[int, int, int, int], expected: tuple[int, int, int]
) -> None:
    request, errors, skipped, overflows = counts
    assert (
        runtime_response_counts(
            request_count=request,
            error_request_count=errors,
            skipped_overflow_count=skipped,
            overflow_count=overflows,
        )
        == expected
    )


@pytest.mark.parametrize(
    "changes, expected_reasons",
    [
        param({"error_count": 11}, [], id="errors"),
        param({"unfinished_slices": 3}, [], id="unfinished_slices"),
        param({"context_overflow_count": 101}, [CONTEXT_OVERFLOW_REASON], id="overflow_still_judged"),
    ],
)  # fmt: skip
def test_compute_submission_outcome_without_submission_config_skips_error_and_slice_limits(
    changes: dict, expected_reasons: list[str]
) -> None:
    clean = {
        "scenario_name": "inferencex-agentx-mvp",
        "validator_submission_valid": True,
        "total_responses": 10_000,
    }
    valid, reasons = compute_submission_outcome(**{**clean, **changes})
    assert valid is (not expected_reasons)
    assert reasons == expected_reasons


@pytest.mark.parametrize(
    "env_name, value, changes, expected_reasons",
    [
        param("AIPERF_AGENTX_ERROR_RATE_LIMIT", "0.002", {"error_count": 20}, [], id="raised_error_limit"),
        param("AIPERF_AGENTX_ERROR_RATE_LIMIT", "0", {"error_count": 1}, [ERROR_RATE_REASON], id="zero_error_limit"),
        param("AIPERF_AGENTX_UNFINISHED_SLICES_LIMIT", "2", {"unfinished_slices": 2}, [], id="raised_slice_limit"),
        param("AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT", "0", {"context_overflow_count": 1}, [CONTEXT_OVERFLOW_REASON], id="zero_overflow_limit"),
    ],
)  # fmt: skip
def test_compute_submission_outcome_agentperf_v2_limits_follow_environment(
    monkeypatch: pytest.MonkeyPatch,
    env_name: str,
    value: str,
    changes: dict,
    expected_reasons: list[str],
) -> None:
    monkeypatch.setenv(env_name, value)
    monkeypatch.setattr(
        aggregate_base_exporter, "Environment", environment_module._Environment()
    )
    clean = {
        "scenario_name": "agentperf-v2",
        "validator_submission_valid": True,
        "require_final_config_match": True,
        "final_config_match": True,
        "total_responses": 10_000,
    }
    valid, reasons = compute_submission_outcome(**{**clean, **changes})
    assert valid is (not expected_reasons)
    assert reasons == expected_reasons
