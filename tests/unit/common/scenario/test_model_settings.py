# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from pytest import param

from aiperf.common.scenario import ScenarioLockError, apply_scenario
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.model_settings import load_model_settings
from aiperf.config.config import BenchmarkConfig
from aiperf.config.resolution.plan import BenchmarkRun

SETTINGS_DIR = AGENTPERF_V2.model_settings_dir
SETTINGS_FILES = sorted(
    file.name.removesuffix(".json")
    for file in (resources.files("aiperf.common.scenario") / SETTINGS_DIR).iterdir()
    if file.name.endswith(".json")
)
KIMI_SAMPLING = load_model_settings(SETTINGS_DIR, "kimi-k3.1-pro").sampling


def build_run(
    subset: str | None = "kimi-k3.1-pro/sets",
    extra: dict[str, Any] | None = None,
    unsafe_override: bool = False,
) -> BenchmarkRun:
    """An agentperf-v2 run of the published dataset, or of a file of the user's own when ``subset`` is None."""
    dataset: dict[str, Any] = (
        {"name": "main", "type": "public", "dataset": "agentperf_v2", "hf_subset": subset}
        if subset
        else {"name": "main", "type": "file", "path": "own.dag.jsonl", "format": "dag_jsonl"}
    )  # fmt: skip
    body = {
        "models": ["served-model"],
        "endpoint": {
            "urls": ["http://localhost:8000/v1/chat/completions"],
            "type": "chat",
            "streaming": True,
            "extra": extra or {},
        },
        "datasets": [dataset],
        "phases": [
            {"name": "profiling", "type": "concurrency", "concurrency": 16, "duration": 7200}
        ],
        "scenario": "agentperf-v2",
        "unsafe_override": unsafe_override,
    }  # fmt: skip
    run = BenchmarkRun(
        benchmark_id="test-run",
        cfg=BenchmarkConfig.model_validate(body),
        artifact_dir=Path("/tmp/aiperf-model-settings-test"),
    )
    if subset is None:
        # The resolver chain, which these tests skip, detects a file's loader.
        run.resolved.dataset_types = {"main": "dag_jsonl"}
    return run


@pytest.mark.parametrize("model", SETTINGS_FILES)
def test_load_model_settings_every_file_loads_and_names_its_own_model(
    model: str,
) -> None:
    settings = load_model_settings(SETTINGS_DIR, model)

    assert settings.model == model
    assert {"temperature", "top_p"} <= settings.sampling.keys()


def test_load_model_settings_model_without_a_file_has_none() -> None:
    assert load_model_settings(SETTINGS_DIR, "no-such-model") is None


def test_apply_scenario_sends_the_models_sampling_fields() -> None:
    run = build_run()

    outcome = apply_scenario(run)

    assert KIMI_SAMPLING.items() <= run.cfg.endpoint.extra.items()
    assert outcome.submission_valid is True


def test_apply_scenario_extra_input_equal_to_the_pinned_value_is_accepted() -> None:
    run = build_run(extra={"temperature": KIMI_SAMPLING["temperature"]})

    assert apply_scenario(run).submission_valid is True


def test_apply_scenario_extra_input_that_differs_from_a_pinned_value_is_refused() -> (
    None
):
    with pytest.raises(ScenarioLockError, match="temperature"):
        apply_scenario(build_run(extra={"temperature": 0.5}))


def test_apply_scenario_unsafe_override_keeps_the_users_value_and_invalidates() -> None:
    run = build_run(extra={"temperature": 0.5}, unsafe_override=True)

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["temperature"] == 0.5
    assert outcome.submission_valid is False
    assert "unsafe_override" in outcome.submission_invalid_reasons


@pytest.mark.parametrize(
    "subset",
    [
        param("no-such-model/sets", id="model-with-no-settings-file"),
        param(None, id="a-file-of-the-users-own"),
    ],
)  # fmt: skip
def test_apply_scenario_no_settings_file_runs_as_an_invalid_submission(
    subset: str | None,
) -> None:
    run = build_run(subset=subset)

    outcome = apply_scenario(run)

    assert "temperature" not in run.cfg.endpoint.extra
    assert outcome.submission_valid is False
    assert outcome.submission_invalid_reasons == ["model_settings_missing"]


@pytest.mark.parametrize("field", AGENTPERF_V2.forbid_extra_inputs)
def test_apply_scenario_extra_input_that_changes_reply_length_is_refused(
    field: str,
) -> None:
    with pytest.raises(ScenarioLockError, match=f"extra_inputs.{field}"):
        apply_scenario(build_run(extra={field: 256}))


def test_apply_scenario_other_extra_inputs_are_kept() -> None:
    run = build_run(extra={"chat_template_kwargs": {"thinking": True}})

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["chat_template_kwargs"] == {"thinking": True}
    assert outcome.submission_valid is True
