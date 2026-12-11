# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command that grades a run again from its saved export."""

from __future__ import annotations

import sys
from pathlib import Path

from cyclopts import App

app = App(name="grade")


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
        levels_for,
        score_export,
    )

    artifacts = ArtifactsConfig(dir=artifact_dir, prefix=profile_export_prefix)
    results_file = artifacts.profile_export_json_file
    requests_file = artifacts.profile_export_jsonl_file
    missing = [str(f) for f in (results_file, requests_file) if not f.is_file()]
    if missing:
        sys.exit(f"Not a run's artifact directory, missing: {', '.join(missing)}")
    results = JsonExportData.model_validate_json(results_file.read_bytes())
    window = results.loop_run.window if results.loop_run else None
    metadata = results.metadata or {}
    # The levels are this aiperf's for the model, whatever the run was graded with.
    subset = (metadata.get("dataset") or {}).get("hf_subset") or ""
    settings = scenario_model_settings(metadata.get("scenario"), subset.split("/")[0])
    score = score_export(requests_file, window, levels_for(settings))
    checks = score.checks + [
        check
        for check in results.run_checks or []
        if check.name not in GRADED_FROM_RECORDS
    ]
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
