# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field, NonNegativeFloat, NonNegativeInt

from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.run_check_models import RunCheck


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


class FirstTokenWaits(AIPerfBaseModel):
    """How long requests waited for a first token, over every request of the run, measured or not.

    A request that ended with no first token waits until its lane next gets one, or until sending stopped, less
    the recorded pauses in which the lane had no request waiting.
    """

    longest_s: NonNegativeFloat | None = Field(
        default=None,
        description="The longest wait, each lane's requests up to its first reply included. None with no requests.",
    )
    longest_after_first_s: NonNegativeFloat | None = Field(
        default=None,
        description="The longest wait among requests after each lane's first reply, which the wait limit grades. "
        "None when no lane sent one.",
    )
    longest_after_first_reply_tokens: NonNegativeFloat | None = Field(
        default=None,
        description="Output tokens of the reply that ended the longest wait after its lane's first reply. None "
        "when that request got no first token, or did not succeed with a token count.",
    )
    longest_after_first_reply_s: NonNegativeFloat | None = Field(
        default=None,
        description="Seconds from that reply's first token to its end. A long reply that came faster than any "
        "server generates arrived whole: the server had generated it before sending anything.",
    )
    longest_after_first_requests_without_first_token: NonNegativeInt | None = Field(
        default=None,
        description="How many requests the longest wait after a lane's first reply runs over, when the request "
        "that waited got no first token: itself and the lane's later ones in a row with none, up to the first "
        "token that ended the wait. None when that request got its own first token.",
    )
    over_5_minutes: NonNegativeInt = Field(
        default=0,
        description="Requests after their lane's first reply that waited longer than 5 minutes.",
    )
    over_invalid: NonNegativeInt = Field(
        default=0,
        description="Requests after their lane's first reply that waited longer than the limit's invalid level.",
    )
    over_5_minutes_sent_before_measuring: NonNegativeInt | None = Field(
        default=None,
        description="How many of over_5_minutes were sent before measuring started, as a server reads again the histories "
        "it dropped during the start. None for a run with no measuring window.",
    )


class ServerSilence(AIPerfBaseModel):
    """The longest time inside the measuring window in which a request was in flight and nothing arrived on any
    request: no chunk of a reply, and no reply ending.

    Reported and not graded. A gap between two chunks of one reply is looked at from one second up, so a time of a
    second or more is exact and a shorter one is the least it can have been. A failed reply is taken to be
    arriving from its first chunk to its last, the two the per-request file keeps of it; a file from an earlier
    client keeps only the first, and the request then counts up to it. A refusal with an HTTP 4xx status is an
    answer and ends a silence; a timeout, a broken connection or a 5xx status is none. A server that refuses connections is not a silence,
    since such a request is in flight for no time: the failed requests show that. Only the measuring window counts.
    """

    longest_s: NonNegativeFloat = Field(
        description="The longest such time. 0 when there was none."
    )
    longest_from_s: NonNegativeFloat | None = Field(
        default=None,
        description="Seconds after measuring started at which it began. None when there was none.",
    )
    requests_in_flight: NonNegativeInt | None = Field(
        default=None,
        description="The most requests in flight at one moment of it, all of them with nothing arriving. A user "
        "can have more than one. None when there was none.",
    )


class LoopScore(AIPerfBaseModel):
    """What a loop run's exported records give: its figures, and the checks graded from them."""

    request_rows: NonNegativeInt = Field(
        default=0, description="Profiling requests read from the per-request file."
    )
    pooled_speed: PooledSpeed = Field(description="The speed each user gets.")
    first_token_waits: FirstTokenWaits | None = Field(
        default=None,
        description="Waits for a first token. None when the export does not name every request's lane.",
    )
    window_throughput: WindowThroughput | None = Field(
        default=None,
        description="The server's rate over the measuring window. None when measuring never started.",
    )
    server_silence: ServerSilence | None = Field(
        default=None,
        description="The longest time inside the measuring window with a request in flight and nothing arriving. "
        "None when measuring never started.",
    )
    checks: list[RunCheck] = Field(
        default_factory=list,
        description="Run checks graded from the records, which make the verdict.",
    )
    checks_slice_requests: list[RunCheck] = Field(
        default_factory=list,
        description="The turn-by-turn checks and the completion rule graded on each user's measured requests alone. "
        "Not part of the verdict.",
    )
