# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field

from aiperf.common.enums import RunCheckStatus
from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel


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


class RunStop(AIPerfBaseModel):
    """Why a run was stopped before its end. A stopped run is an invalid submission."""

    reason: str = Field(description="Reason code, e.g. 'first_reply_cap'.")
    detail: str = Field(description="What happened, with the counts behind it.")
