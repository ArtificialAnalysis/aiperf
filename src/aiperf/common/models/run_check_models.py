# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Literal, Self

from pydantic import (
    ConfigDict,
    Field,
    NonNegativeInt,
    field_validator,
    model_validator,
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


class CheckLevels(AIPerfBaseModel):
    """The levels at which one check flags a run or makes it invalid, in the unit of the check's value.

    A level left out does not apply: a check with no invalid level can only flag.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    flag_below: FiniteFloat | None = Field(
        default=None, description="Flag the run when the value is below this."
    )
    flag_above: FiniteFloat | None = Field(
        default=None, description="Flag the run when the value is above this."
    )
    invalid_below: FiniteFloat | None = Field(
        default=None, description="The run is invalid when the value is below this."
    )
    invalid_above: FiniteFloat | None = Field(
        default=None, description="The run is invalid when the value is above this."
    )
    field_required: bool = Field(
        default=False,
        description="The run is invalid, not only flagged, when the server does not report the field the check "
        "reads.",
    )
    min_count: NonNegativeInt = Field(
        default=0,
        description="Grade only when the check counts at least this many: for the cap checks, capped replies. "
        "With fewer, the check passes.",
    )

    @model_validator(mode="after")
    def _levels_in_order(self) -> Self:
        """Refuse levels that could not be meant, such as an invalid level inside the flag level."""
        order = [
            self.invalid_below,
            self.flag_below,
            self.flag_above,
            self.invalid_above,
        ]
        stated = [level for level in order if level is not None]
        if stated != sorted(stated):
            raise ValueError(
                f"levels out of order: invalid_below <= flag_below <= flag_above <= invalid_above, got {order}"
            )
        return self

    @property
    def grades(self) -> bool:
        """Whether the check can flag or invalidate at all: a model's file may leave a check with no level."""
        stated = (self.flag_below, self.flag_above, self.invalid_below, self.invalid_above)  # fmt: skip
        return self.field_required or any(level is not None for level in stated)

    def status(self, value: float) -> RunCheckStatus:
        """Grade a value against the levels."""
        if _outside(value, self.invalid_below, self.invalid_above):
            return RunCheckStatus.FAIL
        if _outside(value, self.flag_below, self.flag_above):
            return RunCheckStatus.WARN
        return RunCheckStatus.OK

    def in_words(self, unit: str) -> str:
        """The levels as the Run Checks table shows them, e.g. 'warn > 0.5%, fail > 1%'."""
        sides = [
            (label, [("<", below), (">", above)])
            for label, below, above in (
                ("warn", self.flag_below, self.flag_above),
                ("fail", self.invalid_below, self.invalid_above),
            )
        ]
        words = [
            f"{label} "
            + " or ".join(
                f"{sign} {level:g}{unit}" for sign, level in levels if level is not None
            )
            for label, levels in sides
            if any(level is not None for _, level in levels)
        ]
        if self.min_count:
            words.append(f"from {self.min_count} capped replies")
        if self.field_required:
            words.append("fail when not reported")
        return ", ".join(words)


def _outside(value: float, below: float | None, above: float | None) -> bool:
    return (below is not None and value < below) or (
        above is not None and value > above
    )


class RunCheck(AIPerfBaseModel):
    """One end-of-run check on whether a run's results can be trusted."""

    name: str = Field(description="Check identifier, e.g. 'replies_at_cap'.")
    status: RunCheckStatus = Field(
        description="ok, warn or fail; not_reported when the server left out a field the check reads, which is a "
        "flag; not_applicable when the check cannot apply to the run."
    )
    value: FiniteFloat | None = Field(
        default=None,
        description="The figure the limits apply to. None when not reported or not applicable.",
    )

    @field_validator("status", mode="before")
    @classmethod
    def _read_older_status(cls, status: object) -> object:
        """Read 'unavailable', which older results files hold, as not applicable: it carried no flag."""
        older = isinstance(status, str) and status.lower() == "unavailable"
        return "not_applicable" if older else status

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
