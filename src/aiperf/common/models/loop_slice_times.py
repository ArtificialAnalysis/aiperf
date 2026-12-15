# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.run_check_models import RunStop


class MeasuringWindow(AIPerfBaseModel):
    """When a loop run measured, as wall clock time.time_ns()."""

    start_ns: NonNegativeInt = Field(
        description="When measuring started: the scenario's margin after every lane had had a successful first "
        "reply."
    )
    end_ns: NonNegativeInt = Field(description="When measuring ended.")
    ended_by: Literal["time", "slices", "stop", "cancel", "run_limit"] = Field(
        description="What ended it: the measuring time ran out; every lane finished its slice; the run was stopped "
        "early; the run was cancelled, as by an interrupt; or the phase ended some other way, such as at "
        "--benchmark-duration.",
    )


class LoopRun(AIPerfBaseModel):
    """What a loop run's figures need besides its per-request records."""

    lanes: NonNegativeInt = Field(description="Lanes, one per user.")
    window: MeasuringWindow | None = Field(
        default=None, description="None when measuring never started."
    )
    first_replies_ns: NonNegativeInt | None = Field(
        default=None,
        description="When every lane had had a successful first reply, as wall clock time.time_ns(). Measuring "
        "starts the scenario's margin after it. None when some lane never had one, and in an export from before "
        "this was recorded.",
    )
    idle_skips: list[tuple[NonNegativeInt, NonNegativeFloat]] = Field(
        default_factory=list,
        description="Each idle skip of the phase as (wall clock time.time_ns(), seconds skipped): time with no "
        "request in flight or ready, which the run did not wait out. One can fall before the window starts.",
    )
    slice_turns: list[NonNegativeInt] | None = Field(
        default=None,
        description="Per lane, how many of the loop's turns sit in its slice. None in an export from before this "
        "was recorded.",
    )
    slice_turns_before_measuring: list[NonNegativeInt] | None = Field(
        default=None,
        description="Per lane, how many of its slice's turns went out before measuring started and so were not "
        "measured: its first request, any sent again because the first failed, and those sent in the margin before "
        "measuring. A lane with every slice turn among them has nothing left to measure.",
    )


class LoopSliceTimes(AIPerfBaseModel):
    """Time inside each loop lane's slice that the span of its measured requests leaves out."""

    edge_ms: list[NonNegativeFloat] = Field(
        description="Per lane, the recorded pause inside its slice before its first "
        "measured request and before the slice end after its last; for a slice with "
        "no measured request, the pause inside it. Pauses replay in real time."
    )
    idle_skips: list[tuple[NonNegativeInt, NonNegativeFloat]] = Field(
        default_factory=list,
        description="Each global idle skip as (wall clock time.time_ns(), seconds skipped).",
    )
    measured_window_ns: tuple[NonNegativeInt, NonNegativeInt] | None = Field(
        default=None,
        description="When measuring stopped on time, its start and stop as wall clock time.time_ns().",
    )
    measuring_start_s: FiniteFloat | None = Field(
        default=None,
        description="Seconds from the phase's first request to the start of measuring; None when measuring never "
        "started.",
    )
    window_lanes: list[NonNegativeInt] = Field(
        default_factory=list,
        description="The lanes still in their slices when measuring stopped on time. Each counts the measuring "
        "window, to its last measured reply, in place of its slice.",
    )
    run_stop: RunStop | None = Field(
        default=None,
        description="Why the run was stopped before its end; None when it ran to its end.",
    )
    loop_run: LoopRun | None = Field(
        default=None,
        description="The run's lanes, measuring window and idle skips, for the results file.",
    )
