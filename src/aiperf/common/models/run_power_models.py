# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.models.base_models import AIPerfBaseModel


class GpuPower(AIPerfBaseModel):
    """The power of one GPU."""

    gpu_uuid: str = Field(description="The GPU's UUID.")
    hostname: str | None = Field(default=None, description="The node it is in.")
    gpu_index: NonNegativeInt = Field(description="Its index on that node.")
    gpu_model_name: str = Field(description="Its model.")
    window_w: NonNegativeFloat | None = Field(
        default=None,
        description="Mean power over the measuring window, in watts. None with no reading inside it.",
    )
    longest_gap_s: NonNegativeFloat | None = Field(
        default=None,
        description="The longest part of the window with no new reading.",
    )


class RunPower(AIPerfBaseModel):
    """The power of the GPUs over the measuring window, and throughput for each megawatt of it."""

    tokens_per_second_per_megawatt: NonNegativeFloat | None = Field(
        default=None,
        description="The window throughput divided by mean_power_w, in megawatts. None when the power is not known.",
    )
    mean_power_w: NonNegativeFloat | None = Field(
        default=None,
        description="Mean power of all the GPUs together over the measuring window, in watts.",
    )
    no_figure_because: str | None = Field(
        default=None,
        description="Why there is no throughput per megawatt. None when there is.",
    )
    gpus: list[GpuPower] = Field(
        default_factory=list, description="Each GPU counted, once, by its UUID."
    )
