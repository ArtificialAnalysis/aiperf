# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.run_check_models import RunStop


class MeasuringWindow(AIPerfBaseModel):
    """When a loop run measured, in nanoseconds on the same clock as the request times."""

    start_ns: NonNegativeInt = Field(
        description="When measuring started: at first_replies_ns or, in a run with a measuring time, once the server "
        "had been given time to settle from then on."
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
        description="When the wait for the first replies ended, in nanoseconds on the request times' clock: when every "
        "lane had had a successful first reply or, in a run with a measuring time whose scenario settles from the first "
        "tokens, when every lane's first request had given its first token. Such a run settles from then on. None when "
        "some lane never got that far, or when the loop does not wait.",
    )
    requests: NonNegativeInt | None = Field(
        default=None,
        description="Requests that the phase sent, measured or not, without cancelled ones. The per-request file has "
        "one row for each that came back, good or failed.",
    )
    idle_skips: list[tuple[NonNegativeInt, NonNegativeFloat]] = Field(
        default_factory=list,
        description="Each idle skip of the phase as (nanoseconds on the request times' clock, seconds skipped): time with no "
        "request in flight or ready, which the run did not wait out. One can fall before the window starts.",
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
        description="Each global idle skip as (nanoseconds on the request times' clock, seconds skipped).",
    )
    measured_window_ns: tuple[NonNegativeInt, NonNegativeInt] | None = Field(
        default=None,
        description="When measuring stopped on time, its start and stop in nanoseconds on the request times' clock.",
    )
    measuring_start_s: FiniteFloat | None = Field(
        default=None,
        description="Seconds from the phase's first request to the start of measuring; None when measuring never "
        "started.",
    )
    window_lanes: list[NonNegativeInt] = Field(
        default_factory=list,
        description="Every lane, when measuring stopped on time. Each counts the measuring window, to its last "
        "measured reply, in place of its slice.",
    )
    run_stop: RunStop | None = Field(
        default=None,
        description="Why the run was stopped before its end; None when it ran to its end.",
    )
    loop_run: LoopRun | None = Field(
        default=None,
        description="The run's lanes, measuring window and idle skips, for the results file.",
    )
