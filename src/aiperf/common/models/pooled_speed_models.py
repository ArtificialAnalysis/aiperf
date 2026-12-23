# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.models.base_models import AIPerfBaseModel


class SpeedCount(AIPerfBaseModel):
    """Output tokens against the time spent waiting on the model, over one set of requests."""

    output_tokens: NonNegativeFloat = Field(
        description="Output tokens inside the measuring window, reasoning included. A fraction where a reply is only "
        "partly inside it."
    )
    waiting_s: NonNegativeFloat = Field(
        description="Seconds inside the measuring window from sending each request to the end of its reply, summed. A "
        "failed request counts its waiting, with no tokens."
    )
    requests: NonNegativeInt = Field(description="Requests counted.")
    tokens_per_second: NonNegativeFloat | None = Field(
        default=None,
        description="Output tokens divided by the waiting. None with no waiting.",
    )


class AgentSpeed(AIPerfBaseModel):
    """One lane's share of the count."""

    lane: NonNegativeInt = Field(description="The lane, numbered from 0.")
    slice_requests: SpeedCount = Field(
        description="The lane's requests in flight in the measuring window."
    )


class PooledSpeed(AIPerfBaseModel):
    """Pooled speed: total output tokens divided by the total time users spent waiting on the model."""

    slice_requests: SpeedCount = Field(
        description="Every request in flight in the measuring window, for the part of it inside. The name is from when "
        "only each lane's own slice counted."
    )
    agents: list[AgentSpeed] = Field(
        default_factory=list, description="The same count for each lane."
    )


class WindowThroughput(AIPerfBaseModel):
    """The server's rate over the measuring window, on all traffic: the tokens it processed per second.

    Input and output tokens both count, cached input included. A request's input tokens count once, when its first
    token arrives. Its output tokens are spread evenly from the first token to the end of the reply.
    """

    tokens_per_second: NonNegativeFloat | None = Field(
        default=None,
        description="Input plus output tokens, divided by the window's length plus the idle time skipped inside it. "
        "None when that time is zero.",
    )
    input_tokens: NonNegativeFloat = Field(
        description="Input tokens of the requests whose first token arrived inside the window: the recorded "
        "request's count, or the server's where the dataset records none."
    )
    output_tokens: NonNegativeFloat = Field(
        description="Output tokens inside the window, reasoning included. A fraction where a reply is only partly "
        "inside it."
    )
    window_s: NonNegativeFloat = Field(description="The measuring window's length.")
    idle_skipped_s: NonNegativeFloat = Field(
        description="Idle time the run skipped inside the window, which is added to the window's length: skipping "
        "a pause between requests does not make a server faster."
    )
    requests: NonNegativeInt = Field(
        description="Requests that add tokens to the count."
    )
    requests_without_recorded_input: NonNegativeInt = Field(
        default=0,
        description="Of those, the requests whose input tokens are the server's count, because the dataset records "
        "none for the turn.",
    )


class LoopScore(AIPerfBaseModel):
    """What a loop run's exported records give: its figures."""

    pooled_speed: PooledSpeed = Field(description="The speed each user gets.")
    window_throughput: WindowThroughput | None = Field(
        default=None,
        description="The server's rate over the measuring window. None when measuring never started.",
    )
