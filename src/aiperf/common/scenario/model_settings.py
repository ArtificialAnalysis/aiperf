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
    file = resources.files(__package__) / directory / f"{model}.json"
    if not file.is_file():
        return None
    return ModelSettings.model_validate_json(file.read_bytes())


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
