# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command that recomputes a loop run's figures from its saved export."""

from __future__ import annotations

import sys
from pathlib import Path

from cyclopts import App

app = App(name="grade")


@app.default
def grade(artifact_dir: Path, *, profile_export_prefix: str | None = None) -> None:
    """Recompute a loop run's figures from the files it exported.

    Reads ``profile_export.jsonl`` and the measuring window in ``profile_export_aiperf.json``, and prints pooled
    speed, the waits for a first token and the checks graded from them, as JSON. The run computes them the same
    way, from the same file, so the two agree.

    Examples:
        aiperf grade ./results/kimi-k3.1-pro-c16/

    Args:
        artifact_dir: The run's artifact directory.
        profile_export_prefix: The run's --profile-export-prefix, if it set one.
    """
    import orjson

    from aiperf.common.models.export_models import JsonExportData
    from aiperf.config.artifacts import ArtifactsConfig
    from aiperf.metrics.loop_scoring import score_export

    artifacts = ArtifactsConfig(dir=artifact_dir, prefix=profile_export_prefix)
    results_file = artifacts.profile_export_json_file
    requests_file = artifacts.profile_export_jsonl_file
    missing = [str(f) for f in (results_file, requests_file) if not f.is_file()]
    if missing:
        sys.exit(f"Not a run's artifact directory, missing: {', '.join(missing)}")
    results = JsonExportData.model_validate_json(results_file.read_bytes())
    if results.loop_run is None:
        sys.exit(
            f"{results_file} has no loop_run: not a loop run, or one from before it was exported."
        )
    score = score_export(requests_file, results.loop_run.window)
    sys.stdout.write(
        orjson.dumps(score.model_dump(mode="json"), option=orjson.OPT_INDENT_2).decode()
        + "\n"
    )
