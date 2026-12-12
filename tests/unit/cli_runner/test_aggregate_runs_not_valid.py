# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson

from aiperf.cli_runner._aggregate import _runs_not_valid
from aiperf.orchestrator.models import RunResult


def run_with_verdict(directory: Path, label: str, valid: bool | None) -> RunResult:
    """A run whose results file holds the verdict the run reached; None writes no results file."""
    artifacts = directory / label
    artifacts.mkdir()
    if valid is not None:
        results = {"metadata": {"scenario": "agentperf-v2", "submission_valid": valid}}
        (artifacts / "profile_export_aiperf.json").write_bytes(orjson.dumps(results))
    return RunResult(label=label, success=True, artifacts_path=artifacts)


def test_runs_not_valid_names_each_run_its_own_results_call_invalid(
    tmp_path: Path,
) -> None:
    runs = [
        run_with_verdict(tmp_path, "run_0001", valid=True),
        # A failed check or an early stop: the run's own file says so.
        run_with_verdict(tmp_path, "run_0002", valid=False),
    ]

    assert _runs_not_valid(runs) == ["run_0002"]


def test_runs_not_valid_run_with_no_results_file_is_not_named(tmp_path: Path) -> None:
    runs = [run_with_verdict(tmp_path, "run_0001", valid=None)]

    assert _runs_not_valid(runs) == []
