# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a scenario pins for each model it runs, one JSON file per model."""

from __future__ import annotations

from importlib import resources

from pydantic import ConfigDict, Field

from aiperf.common.finite import FiniteFloat
from aiperf.common.models import AIPerfBaseModel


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


def load_model_settings(directory: str, model: str) -> ModelSettings | None:
    """Read a model's settings from ``directory`` beside this module; None when the model has no file."""
    file = resources.files(__package__) / directory / f"{model}.json"
    if not file.is_file():
        return None
    return ModelSettings.model_validate_json(file.read_bytes())
