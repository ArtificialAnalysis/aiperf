# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command that grades a run again from its saved export."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from cyclopts import App

if TYPE_CHECKING:
    from aiperf.common.models.export_models import JsonExportData
    from aiperf.common.models.run_check_models import RunCheck

app = App(name="grade")


def _run_model(results: JsonExportData) -> str | None:
    """The model folder of the run's dataset, from its results file: an older file gives it only in its config."""
    dataset = (results.metadata or {}).get("dataset") or {}
    subset = dataset.get("hf_subset")
    if not subset and results.input_config is not None:
        datasets = results.input_config.model_dump().get("datasets") or [{}]
        subset = datasets[0].get("hf_subset")
    return subset.split("/")[0] if subset else None


def _no_count_of_requests() -> RunCheck:
    """A flag for a results file that does not say how many requests the run counted, so a per-request file cut
    short later cannot be told from a whole one."""
    from aiperf.common.enums import RunCheckStatus
    from aiperf.common.models.run_check_models import RunCheck

    return RunCheck(
        name="request_records",
        status=RunCheckStatus.NOT_REPORTED,
        limits="fail when missing",
        detail="The results file does not say how many requests the run counted, so the per-request file cannot "
        "be checked against it.",
    )


@app.default
def grade(artifact_dir: Path, *, profile_export_prefix: str | None = None) -> None:
    """Grade a run again from the files it exported.

    Reads ``profile_export.jsonl`` and ``profile_export_aiperf.json``, and prints as JSON the run's figures, its
    checks and whether it is a valid submission. The run grades itself the same way, from the same file, so the
    two agree; a later aiperf grades an older run by its own rules.

    A check that is not graded from the per-request records, such as ``acceptance_length``, is carried over as the
    run left it. So is a reason that is not a failed check, such as ``run_stopped:dead_server``.

    Examples:
        aiperf grade ./results/kimi-k3.1-pro-c16/

    Args:
        artifact_dir: The run's artifact directory.
        profile_export_prefix: The run's --profile-export-prefix, if it set one.
    """
    import orjson

    from aiperf.common.enums import RunCheckStatus
    from aiperf.common.models.export_models import JsonExportData
    from aiperf.common.scenario.model_settings import scenario_model_settings
    from aiperf.config.artifacts import ArtifactsConfig
    from aiperf.metrics.loop_grading import (
        GRADED_FROM_RECORDS,
        check_rows_all_there,
        levels_for,
        score_export,
        with_one_records_check,
    )

    artifacts = ArtifactsConfig(dir=artifact_dir, prefix=profile_export_prefix)
    results_file = artifacts.profile_export_json_file
    requests_file = artifacts.profile_export_jsonl_file
    missing = [str(f) for f in (results_file, requests_file) if not f.is_file()]
    if missing:
        sys.exit(f"Not a run's artifact directory, missing: {', '.join(missing)}")
    results = JsonExportData.model_validate_json(results_file.read_bytes())
    metadata = results.metadata or {}
    # The levels are this aiperf's for the model, whatever the run was graded with.
    settings = scenario_model_settings(metadata.get("scenario"), _run_model(results))
    try:
        score = score_export(requests_file, results.loop_run, levels_for(settings))
    except (orjson.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        sys.exit(f"Could not read {requests_file} as a run's per-request file: {e!r}")
    checks = score.checks + [
        check
        for check in results.run_checks or []
        if check.name not in GRADED_FROM_RECORDS
    ]
    short = check_rows_all_there(score.request_rows, results.request_rows)
    if short is None and results.request_rows is None and results.loop_run is not None:
        short = _no_count_of_requests()
    # A failure the run stored, or one found in the rows, is never replaced by the lesser finding.
    checks = with_one_records_check(checks, short)
    reasons = [
        reason
        for reason in metadata.get("submission_invalid_reasons") or []
        if not reason.startswith("run_check_failed:")
    ] + [
        f"run_check_failed:{check.name}"
        for check in checks
        if check.status == RunCheckStatus.FAIL
    ]
    graded = {
        "pooled_speed": score.pooled_speed,
        "window_throughput": score.window_throughput,
        "first_token_waits": score.first_token_waits,
        "run_checks": checks,
        "run_checks_all_traffic": score.checks_all_traffic,
        # None for a run with no scenario, which has no verdict.
        "submission_valid": None
        if metadata.get("submission_valid") is None
        else not reasons,
        "submission_invalid_reasons": reasons,
    }
    sys.stdout.write(
        orjson.dumps(
            {
                key: value.model_dump(mode="json")
                if hasattr(value, "model_dump")
                else value
                for key, value in graded.items()
            },
            default=lambda value: value.model_dump(mode="json"),
            option=orjson.OPT_INDENT_2,
        ).decode()
        + "\n"
    )
