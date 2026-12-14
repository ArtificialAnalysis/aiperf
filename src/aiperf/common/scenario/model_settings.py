# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a scenario pins for each model it runs, one JSON file per model."""

from __future__ import annotations

import re
from importlib import resources
from typing import TYPE_CHECKING, Any, Self

from pydantic import ConfigDict, Field, PositiveInt, model_validator

from aiperf.common.finite import FiniteFloat
from aiperf.common.models import AIPerfBaseModel
from aiperf.common.models.run_check_models import CheckLevels

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
)


class ModelSettings(AIPerfBaseModel):
    """The settings pinned for one model's runs: the start of its pinned benchmark configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        description="The model's folder in the dataset, such as 'kimi-k3.1-pro'."
    )
    sampling: dict[str, int | FiniteFloat] = Field(
        description="Sampling fields sent on every request, so that no server default applies: the values the "
        "model's sessions were recorded with, and neutral values for the rest.",
    )
    sampling_also_accepted: dict[str, list[int | FiniteFloat]] = Field(
        default_factory=dict,
        description="Other values a sampling field may be given with --extra-inputs, for a server that writes the "
        "same setting another way. TensorRT-LLM takes top_k 0 for 'no limit' and refuses -1; SGLang takes -1 and "
        "refuses 0.",
    )
    chat_template_kwargs_accepted: list[dict[str, Any]] = Field(
        default_factory=list,
        description="The chat_template_kwargs values --extra-inputs may give for this model: those a server needs "
        "to reason as the recording did. Any other value, such as one that turns reasoning off, is refused.",
    )
    max_output_tokens: PositiveInt | None = Field(
        default=None,
        description="The most output tokens any request may ask for: the top of the dataset's cap formula. A turn "
        "that asks for more, or names no cap, is sent with this one.",
    )
    checks: dict[str, CheckLevels] = Field(
        default_factory=dict,
        description="The levels of each run check, by the check's name. A check left out keeps the levels the "
        "client ships with.",
    )

    @model_validator(mode="after")
    def _sampling_sets_every_field(self) -> Self:
        # The scenario lets --extra-inputs hold these fields and no others, so a file that pins fewer would leave
        # one free, and one that pins more would have its own field refused.
        missing = sorted(set(SAMPLING_FIELDS) - self.sampling.keys())
        unknown = sorted(self.sampling.keys() - set(SAMPLING_FIELDS))
        if missing or unknown:
            raise ValueError(
                f"sampling must set exactly {', '.join(SAMPLING_FIELDS)}: "
                f"missing {', '.join(missing) or 'none'}; not a sampling field: {', '.join(unknown) or 'none'}"
            )
        return self

    @model_validator(mode="after")
    def _alternatives_are_for_sampling_fields(self) -> Self:
        unknown = sorted(self.sampling_also_accepted.keys() - self.sampling.keys())
        if unknown:
            raise ValueError(
                f"sampling_also_accepted names fields that sampling does not set: {', '.join(unknown)}"
            )
        return self

    def accepts(self, field: str, given: Any) -> bool:
        """Whether a value given for a sampling field is the pinned one, or another way of writing it."""
        values = [self.sampling[field], *self.sampling_also_accepted.get(field, [])]
        return not all(differs_from_pinned(given, value) for value in values)


def load_model_settings(directory: str, model: str) -> ModelSettings | None:
    """Read a model's settings from ``directory`` beside this module; None when the model has no file."""
    # The name comes from the command line and becomes part of a path.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):
        return None
    file = _settings_file(directory, model)
    if not file.is_file():
        return None
    settings = ModelSettings.model_validate_json(file.read_bytes())
    # Imported here: the checks' module reads these settings.
    from aiperf.metrics.loop_grading import DEFAULT_LEVELS

    unknown = sorted(settings.checks.keys() - DEFAULT_LEVELS.keys())
    if unknown:
        # Found now, not when the run is graded at its end.
        raise ValueError(
            f"{model}.json names checks that do not exist: {', '.join(unknown)}"
        )
    return settings


def _settings_file(directory: str, model: str) -> Any:
    return resources.files(__package__) / directory / f"{model}.json"


def model_settings_record(run: BenchmarkRun | None) -> dict[str, Any] | None:
    """What a run's results say of the model's pinned settings: the model, a digest of its settings file, the
    sampling values the run sent and the most a turn may ask for. None for a run with no settings file.

    The values sent can differ from the file's by an accepted alternative, such as top_k 0, or under an override.
    """
    import hashlib

    from aiperf.common.scenario.registry import SCENARIOS

    settings = run_model_settings(run)
    if settings is None:
        return None
    scenario = SCENARIOS[run.cfg.scenario]
    file = _settings_file(scenario.model_settings_dir, settings.model)
    return {
        "model": settings.model,
        "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "sampling": {
            field: run.cfg.endpoint.extra.get(field) for field in settings.sampling
        },
        "max_output_tokens": settings.max_output_tokens,
    }


def dataset_model(run: BenchmarkRun) -> str | None:
    """The model folder of a public dataset's subset, such as 'kimi-k3.1-pro' for 'kimi-k3.1-pro/sets'."""
    from aiperf.config.dataset import PublicDataset

    dataset = run.cfg.get_default_dataset()
    subset = dataset.hf_subset if isinstance(dataset, PublicDataset) else None
    return subset.split("/")[0] if subset else None


def scenario_model_settings(
    scenario_name: str | None, model: str | None
) -> ModelSettings | None:
    """The settings a scenario pins for a model. None when it pins none."""
    from aiperf.common.scenario.registry import SCENARIOS

    scenario = SCENARIOS.get(scenario_name or "")
    if scenario is None or scenario.model_settings_dir is None or not model:
        return None
    return load_model_settings(scenario.model_settings_dir, model)


def run_model_settings(run: BenchmarkRun | None) -> ModelSettings | None:
    """The settings pinned for a run: its scenario's file for the dataset's model. None when it has none."""
    if run is None:
        return None
    return scenario_model_settings(
        getattr(run.cfg, "scenario", None), dataset_model(run)
    )


def differs_from_pinned(given: Any, pinned: int | float) -> bool:
    """Whether a value given for a pinned field is another value. True is not 1: a boolean is never the number."""
    return isinstance(given, bool) or given != pinned
