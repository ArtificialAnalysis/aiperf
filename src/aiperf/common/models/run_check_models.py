# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal

from pydantic import (
    Field,
    NonNegativeInt,
)

from aiperf.common.enums import RunCheckStatus
from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel

CutOffIn = Literal["reasoning", "answer", "tool_call"]


class CappedReply(AIPerfBaseModel):
    """What a reply that ran until max_tokens was writing when the cap stopped it."""

    cut_off_in: CutOffIn = Field(
        description="The part of the reply the cap cut off: reasoning, answer or tool call."
    )
    compression_pct: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=100,
        description="Share of the reply's text that zlib removes; loops compress by over "
        "80%. None when the reply has no text.",
    )
    text_tail: str = Field(
        description="The last characters of the reply's reasoning and answer text."
    )


class LengthSummary(AIPerfBaseModel):
    """Distribution of reply lengths in output tokens."""

    p50: FiniteFloat = Field(ge=0, description="Median reply length.")
    p90: FiniteFloat = Field(ge=0, description="90th percentile reply length.")
    p99: FiniteFloat = Field(ge=0, description="99th percentile reply length.")
    share_at_least_2048_pct: FiniteFloat = Field(
        ge=0, le=100, description="Percent of replies of 2,048 tokens or more."
    )
    share_at_least_4096_pct: FiniteFloat = Field(
        ge=0, le=100, description="Percent of replies of 4,096 tokens or more."
    )


class RunDiagnostics(AIPerfBaseModel):
    """Figures behind the run checks that compare a replay with its recording."""

    replies_compared: int = Field(
        ge=0, description="Measured replies whose turn has a recorded reply length."
    )
    replay_lengths: LengthSummary | None = Field(
        default=None,
        description="Lengths of those replies in this run. None when none were compared.",
    )
    recorded_lengths: LengthSummary | None = Field(
        default=None,
        description="Recorded lengths on the same turns. None when none were compared.",
    )
    capped_replies: int = Field(
        ge=0, description="Measured replies that reached max_tokens."
    )
    capped_where_recording_reached_cap: int = Field(
        ge=0,
        description="Capped replies whose turn's recorded reply also reached max_tokens.",
    )
    capped_cut_off_in: dict[CutOffIn, NonNegativeInt] = Field(
        default_factory=dict,
        description="Capped replies by the part of the reply the cap cut off.",
    )


class RunCheck(AIPerfBaseModel):
    """One end-of-run check on whether a run's results can be trusted."""

    name: str = Field(description="Check identifier, e.g. 'replies_at_cap'.")
    status: RunCheckStatus = Field(
        description="ok, warn, fail, or unavailable when the run lacks the data."
    )
    value: FiniteFloat | None = Field(
        default=None,
        description="The figure the limits apply to. None when unavailable.",
    )
    limits: str = Field(description="The warn and fail limits, in words.")
    detail: str = Field(description="What was measured, with the counts behind it.")


class CappedReplyRow(CappedReply):
    """One reply that reached max_tokens, as a line of the capped replies export."""

    conversation_id: str | None = Field(
        default=None, description="Conversation of the turn, as in inputs.json."
    )
    turn_index: int | None = Field(
        default=None, ge=0, description="Index of the turn within its conversation."
    )
    x_request_id: str | None = Field(
        default=None,
        description="The request's X-Request-ID, as in profile_export.jsonl.",
    )
    outside_slice: bool = Field(
        default=False,
        description="True when the request was sent for load, not measurement; the "
        "run checks count only measured replies.",
    )
    max_tokens: int | None = Field(
        default=None, ge=1, description="The output cap sent with the request."
    )
    output_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Output tokens of the reply, reasoning included.",
    )
    reasoning_tokens: int | None = Field(
        default=None, ge=0, description="Reasoning tokens of the reply."
    )
    recorded_output_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Output tokens of the recorded reply on this turn.",
    )
    finish_reason: str | None = Field(
        default=None, description="Why the server stopped the reply."
    )


class RunStop(AIPerfBaseModel):
    """Why a run was stopped before its end. A stopped run is an invalid submission."""

    reason: str = Field(description="Reason code, e.g. 'first_reply_cap'.")
    detail: str = Field(description="What happened, with the counts behind it.")

    @staticmethod
    def kept(earlier: "RunStop | None", later: "RunStop | None") -> "RunStop | None":
        """The stop a run keeps when a later phase reports its own: the earliest, except that a stop for the
        run's own limit gives way to any other. A later phase that ran to its end wipes nothing."""
        if earlier is None or later is None:
            return earlier or later
        only_a_limit = earlier.reason == "run_limit" and later.reason != "run_limit"
        return later if only_a_limit else earlier
