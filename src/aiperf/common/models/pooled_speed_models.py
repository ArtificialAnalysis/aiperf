# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.models.base_models import AIPerfBaseModel


class SpeedCount(AIPerfBaseModel):
    """Output tokens against the time spent waiting on the model, over one set of requests."""

    output_tokens: NonNegativeFloat = Field(
        description="Output tokens, reasoning included. A fraction where a reply is only partly inside the window."
    )
    waiting_s: NonNegativeFloat = Field(
        description="Seconds from sending each request to the end of its reply, summed. A failed request counts "
        "its waiting, with no tokens."
    )
    requests: NonNegativeInt = Field(description="Requests counted.")
    tokens_per_second: NonNegativeFloat | None = Field(
        default=None,
        description="Output tokens divided by the waiting. None with no waiting.",
    )


class AgentSpeed(AIPerfBaseModel):
    """One lane's share of the two counts."""

    lane: NonNegativeInt = Field(description="The lane, numbered from 0.")
    slice_requests: SpeedCount = Field(
        description="The lane's measured requests, each whole."
    )
    all_traffic: SpeedCount | None = Field(
        default=None,
        description="Every request the lane had in flight inside the measuring window, clipped to it.",
    )


class PooledSpeed(AIPerfBaseModel):
    """Pooled speed: total output tokens divided by the total time users spent waiting on the model."""

    slice_requests: SpeedCount = Field(
        description="Counting each lane's own slice, every request whole."
    )
    all_traffic: SpeedCount | None = Field(
        default=None,
        description="Counting every request in flight inside the measuring window, clipped to it, the requests "
        "lanes send past their slices included. None when the run has no measuring window.",
    )
    agents: list[AgentSpeed] = Field(
        default_factory=list, description="The same two counts for each lane."
    )
