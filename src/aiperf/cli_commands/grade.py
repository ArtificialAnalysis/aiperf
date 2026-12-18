# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command that grades a run again from its saved export."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from cyclopts import App, Parameter

if TYPE_CHECKING:
    from aiperf.common.models.export_models import JsonExportData
    from aiperf.common.models.pooled_speed_models import LoopScore
    from aiperf.common.models.run_check_models import RunCheck

app = App(name="grade")


def _run_model(results: JsonExportData, input_config: dict[str, Any]) -> str | None:
    """The model folder of the run's dataset, from its results file: an older file gives it only in its config."""
    metadata = getattr(results, "metadata", None) or {}
    held_to = (metadata.get("model_settings") or {}).get("model")
    if held_to:
        return held_to
    dataset = metadata.get("dataset") or {}
    subset = dataset.get("hf_subset")
    if not subset:
        datasets = input_config.get("datasets") or [{}]
        subset = datasets[0].get("hf_subset")
    return subset.split("/")[0] if subset else None


def _named_gpus(results: JsonExportData) -> list[str]:
    """The GPUs the run named as serving the model."""
    throughput = results.window_throughput
    power = throughput and throughput.power
    if power is None or not power.gpus_named:
        return []
    named = [gpu.gpu_uuid for gpu in power.gpus] + power.gpus_without_readings
    return list(dict.fromkeys(named))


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


def _kept_if_not_graded_again(again: RunCheck, stored: RunCheck | None) -> RunCheck:
    """The check as graded again, or the one the run stored when the saved file cannot support the check.

    An older export lacks fields a later check reads, such as the time of the last content. The regrade then
    has nothing to grade, while the run graded the check from what it held in memory: that result stands.
    """
    from aiperf.common.enums import RunCheckStatus

    graded = (RunCheckStatus.OK, RunCheckStatus.WARN, RunCheckStatus.FAIL)
    if stored is None or again.status in graded or stored.status not in graded:
        return again
    detail = (
        f"{stored.detail} Kept as the run graded it: the saved file cannot support this check "
        f"({again.detail})"
    )
    return stored.model_copy(update={"detail": detail})


def _carried_over(check: RunCheck) -> RunCheck:
    """A check the run stored, by today's rule: with no acceptance length, the flag is for metrics not read."""
    from aiperf.common.enums import RunCheckStatus
    from aiperf.metrics.run_checks import (
        ACCEPTANCE_LENGTH_LIMITS,
        status_of_acceptance_length,
    )

    gave_none = (RunCheckStatus.NOT_REPORTED, RunCheckStatus.NOT_APPLICABLE)
    if check.name != "acceptance_length" or check.status not in gave_none:
        return check
    return check.model_copy(
        update={
            "status": status_of_acceptance_length(
                check.detail or "", given=check.value is not None
            ),
            "limits": ACCEPTANCE_LENGTH_LIMITS,
        }
    )


def _checks(score: LoopScore, results: JsonExportData) -> list[RunCheck] | None:
    """The run's checks: graded again from the records where the file supports it, else as the run left them. None
    for a run whose scenario runs no checks."""
    from aiperf.metrics.loop_grading import (
        CARRIED_OVER,
        check_rows_all_there,
        with_one_records_check,
    )

    if results.run_checks is None:
        return None
    stored = {check.name: check for check in results.run_checks}
    checks = [
        _kept_if_not_graded_again(check, stored.get(check.name))
        for check in score.checks
    ]
    # A stored request_records failure is kept beside one found now: the two are made one check below.
    graded_again = {check.name for check in checks} - {"request_records"}
    checks += [
        _carried_over(check)
        for name, check in stored.items()
        if name in CARRIED_OVER and name not in graded_again
    ]
    short = check_rows_all_there(score.request_rows, results.request_rows)
    if short is None and results.request_rows is None and results.loop_run is not None:
        short = _no_count_of_requests()
    # A failure the run stored, or one found in the rows, is never replaced by the lesser finding.
    return with_one_records_check(checks, short)


def _reasons(
    results: JsonExportData, checks: list[RunCheck] | None, *, settings_missing: bool
) -> list[str]:
    """Why the run is not a valid submission. A stop and a cancel are read from the results themselves, so a
    reasons list that lost one does not make the run valid."""
    from aiperf.common.enums import RunCheckStatus
    from aiperf.common.scenario.registry import SCENARIOS
    from aiperf.exporters.aggregate.aggregate_base_exporter import RUN_CANCELLED_REASON

    metadata = getattr(results, "metadata", None) or {}
    reasons = [
        reason
        for reason in metadata.get("submission_invalid_reasons") or []
        if not reason.startswith("run_check_failed:")
    ]
    # A run made before these settings made a run invalid listed them as changed and nothing more.
    scenario = SCENARIOS.get(metadata.get("scenario") or "")
    changed = metadata.get("changed_settings") or {}
    found = [
        f"run_stopped:{results.run_stop.reason}" if results.run_stop else "",
        RUN_CANCELLED_REASON if results.was_cancelled else "",
        "model_settings_missing" if settings_missing else "",
        *(
            f"changed_setting:{name}"
            for name in (scenario.invalidating_settings if scenario else ())
            if name in changed
        ),
    ]
    reasons += [reason for reason in found if reason and reason not in reasons]
    return reasons + [
        f"run_check_failed:{check.name}"
        for check in checks or []
        if check.status == RunCheckStatus.FAIL
    ]


@app.default
def grade(
    artifact_dir: Path,
    *,
    profile_export_prefix: str | None = None,
    model: str | None = None,
    serving_gpus: Annotated[
        list[str] | None, Parameter(consume_multiple=True, negative=())
    ] = None,
) -> None:
    """Grade a run again from the files it exported.

    Reads ``profile_export.jsonl``, ``profile_export_aiperf.json`` and, for the power, ``gpu_telemetry_export.jsonl``.
    Prints as JSON the run's figures, its checks and whether it is a valid submission. The run grades itself the same way, from the same file, so the
    two agree; a later aiperf grades an older run by its own rules.

    Taken from the results file as the run left them: the measuring window and idle skips, a check that is not
    graded from the per-request records, such as ``acceptance_length``, a check the saved file cannot support,
    and a reason that is not a failed check, such as ``unsafe_override``. A stop is read from ``run_stop``.

    Examples:
        aiperf grade ./results/kimi-k3.1-pro-c16/
        aiperf grade ./results/held-out-c16/ --model kimi-k3.1-pro

    Args:
        artifact_dir: The run's artifact directory.
        profile_export_prefix: The run's --profile-export-prefix, if it set one.
        model: The model whose levels grade the run, such as kimi-k3.1-pro. Needed for a run made from a file of
            your own, whose results do not name the dataset's model.
        serving_gpus: The GPUs that served the model: UUIDs, or files that list them one to a line. Left out, the ones
            the run named. The saved file holds every GPU the run read, so they can be named afterwards.
    """
    import orjson

    from aiperf.common.models.export_models import JsonExportData
    from aiperf.common.scenario.model_settings import scenario_model_settings
    from aiperf.common.scenario.registry import SCENARIOS
    from aiperf.config.artifacts import ArtifactsConfig
    from aiperf.config.gpu_telemetry import read_gpu_list
    from aiperf.metrics.loop_grading import (
        CHECK_THAT_READS,
        levels_for,
        score_export,
        without_requiring,
    )

    artifacts = ArtifactsConfig(dir=artifact_dir, prefix=profile_export_prefix)
    results_file = artifacts.profile_export_json_file
    requests_file = artifacts.profile_export_jsonl_file
    if not results_file.is_file():
        sys.exit(f"Not a run's artifact directory, missing: {results_file}")
    exported = orjson.loads(results_file.read_bytes())
    # Checked as a new run's, the settings would need the files and libraries of the machine that made the run.
    input_config = exported.pop("input_config", None) or {}
    results = JsonExportData.model_validate(exported)
    # A run in which no request ended wrote no per-request file, and its results say it counted none.
    if not requests_file.is_file() and results.request_rows != 0:
        sys.exit(f"Not a run's artifact directory, missing: {requests_file}")
    metadata = getattr(results, "metadata", None) or {}
    scenario = SCENARIOS.get(metadata.get("scenario") or "")
    # The levels are this aiperf's for the model, whatever the run was graded with.
    model = model or _run_model(results, input_config)
    settings = scenario_model_settings(metadata.get("scenario"), model)
    pins_settings = scenario is not None and scenario.model_settings_dir is not None
    try:
        levels = levels_for(settings)
    except ValueError as e:
        sys.exit(f"Could not read the settings of {model}: {e}")
    # A run from before a missing field failed a run: what its file lacks, its own client may have left out.
    if "server_cannot_report" not in metadata:
        levels = without_requiring(levels, CHECK_THAT_READS)
    # One from before power was checked read no idle power, and said nothing when it had none.
    if all(check.name != "power_coverage" for check in results.run_checks or ()):
        levels = without_requiring(levels, ["power"])
    declared = metadata.get("server_cannot_report") or ()
    try:
        gpus = read_gpu_list(serving_gpus) if serving_gpus else _named_gpus(results)
    except ValueError as e:
        sys.exit(f"Could not use --serving-gpus: {e}")
    try:
        score = score_export(
            requests_file,
            results.loop_run,
            levels,
            declared=declared,
            telemetry_file=artifacts.profile_export_gpu_telemetry_jsonl_file,
            serving_gpus=gpus,
        )
    except (orjson.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        sys.exit(f"Could not read {requests_file} as a run's per-request file: {e!r}")
    checks = _checks(score, results)
    reasons = _reasons(
        results, checks, settings_missing=pins_settings and settings is None
    )
    graded = {
        "pooled_speed": score.pooled_speed,
        "window_throughput": score.window_throughput,
        "request_figures": score.request_figures,
        "server_silence": score.server_silence,
        "first_token_waits": score.first_token_waits,
        "run_checks": checks,
        "run_checks_slice_requests": None
        if checks is None
        else score.checks_slice_requests,
        # Which levels graded the run: the model's own, or the ones the client ships with for a model it has no file for.
        "graded_with": {"model": model, "levels": "model" if settings else "default"},
        # None for a run with no scenario, which has no verdict.
        "submission_valid": None
        if metadata.get("submission_valid") is None
        else not reasons,
        "submission_invalid_reasons": reasons,
        # As the run recorded them; None for a run whose aiperf recorded none.
        "changed_settings": metadata.get("changed_settings"),
        "server_cannot_report": metadata.get("server_cannot_report"),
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
