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
    idle_w: NonNegativeFloat | None = Field(
        default=None,
        description="Mean power just before the run's first request, with the model loaded and nothing sent, in "
        "watts. None when it was not read for long enough.",
    )
    longest_gap_s: NonNegativeFloat | None = Field(
        default=None,
        description="The longest part of the window with no new reading.",
    )


class RunPower(AIPerfBaseModel):
    """The power of the GPUs, and throughput for each megawatt of it.

    Covers the same time as the throughput: the measuring window, plus the idle time the run skipped inside it. The
    GPUs are taken to have drawn their idle power for the skipped time, as they do while no user has a request in
    flight.
    """

    tokens_per_second_per_megawatt: NonNegativeFloat | None = Field(
        default=None,
        description="The window throughput divided by mean_power_w, in megawatts. None when the power is not known.",
    )
    mean_power_w: NonNegativeFloat | None = Field(
        default=None,
        description="Mean power of all the GPUs together, in watts: energy_j over the window's length plus the idle "
        "time skipped inside it.",
    )
    energy_j: NonNegativeFloat | None = Field(
        default=None,
        description="Energy of the GPUs: window_power_w over the window, plus idle_power_w over the idle time skipped.",
    )
    window_power_w: NonNegativeFloat | None = Field(
        default=None,
        description="Mean power of all the GPUs together over the measuring window alone.",
    )
    idle_power_w: NonNegativeFloat | None = Field(
        default=None,
        description="Power of all the GPUs together with the model loaded and nothing sent. None when it was not read "
        "on every one.",
    )
    no_figure_because: str | None = Field(
        default=None,
        description="Why there is no throughput per megawatt. None when there is.",
    )
    gpus_named: bool = Field(
        default=False,
        description="Whether the run named the GPUs that serve the model (--serving-gpus). If not, there is no figure, "
        "and gpus lists every GPU that was read.",
    )
    gpus: list[GpuPower] = Field(
        default_factory=list,
        description="Each GPU named as serving, once, by its UUID, or every one that was read when none was named.",
    )
    gpus_left_out: list[str] = Field(
        default_factory=list,
        description="UUIDs of GPUs that were read and are not among the ones named as serving.",
    )
    gpus_without_readings: list[str] = Field(
        default_factory=list,
        description="UUIDs of GPUs named as serving that gave no power reading in the measuring window.",
    )
