# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.run_check_models import RunStop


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
