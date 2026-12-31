# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import Any

from pydantic import ConfigDict, Field, PositiveFloat

from aiperf.common.enums import CacheBustTarget
from aiperf.common.models import AIPerfBaseModel
from aiperf.plugin.enums import TimingMode


class LoopRules(AIPerfBaseModel):
    """How a scenario lays lanes out on the loop of sessions in its dataset."""

    model_config = ConfigDict(frozen=True)

    burn_in_seconds: float = Field(
        ge=0, description="Loop time each lane replays, unmeasured, before its slice."
    )
    measure_after_first_replies: bool = Field(
        default=False,
        description="Send every lane's first request at once and hold every other request until every lane has had a "
        "successful first reply, then start measuring, so the uncached first requests have cleared the server before "
        "anything is measured. A lane whose first request fails sends its next request in its place.",
    )
    measure_for_seconds: float | None = Field(
        default=None,
        gt=0,
        description="When set, measuring stops this long after it starts: no new requests go out, and the requests in "
        "flight finish and count. Every request sent in that time is measured, whichever lane's slice holds it. "
        "AIPERF_LOOP_MEASURE_FOR_SECONDS replaces it.",
    )
    open_request_silence_seconds: float | None = Field(
        default=None,
        gt=0,
        description="When set, a request still open once measuring has ended is given up when nothing has arrived for "
        "this long since then, and recorded as failed. The run then ends as usual. A reply that still streams is left to finish. "
        "None waits as long as it takes.",
    )
    settle_seconds: float = Field(
        default=0,
        ge=0,
        description="In a run with a measuring time, how long measuring waits after the first replies. The "
        "server is slower than it goes on to be until the held requests have cleared.",
    )
    measure_for_from_users: int | None = Field(
        default=None,
        ge=1,
        description="When set, the measuring time applies only to runs with at least this many users; smaller runs "
        "measure every slice to its end.",
    )
    measure_wait_cap_seconds: float | None = Field(
        default=None,
        gt=0,
        description="When set, the longest wall time from the phase's first request to wait for the first replies, or "
        "for their first tokens where those are enough. Past it, the run is stopped. "
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS overrides "
        "it; none waits as long as it takes.",
    )
    first_token_wait_cap_seconds: float | None = Field(
        default=None,
        gt=0,
        description="When set, the longest a request may wait for its first token while measuring. Past it, the run is "
        "stopped. A wait from before measuring counts from the start of measuring, and a silence after the first token "
        "does not count. AIPERF_LOOP_FIRST_TOKEN_WAIT_CAP_SECONDS overrides it; none waits as long as it takes.",
    )
    settle_from_first_tokens: bool = Field(
        default=False,
        description="In a run with a measuring time, a lane's first request counts as answered at its first token: the "
        "server has then read it. The wait for the first replies ends once every lane has one, though long replies are "
        "still being written. Until then, a first request that fails after its first token is replaced as any other. "
        "When false, and in a run without a measuring time, the wait lasts until every first reply has ended.",
    )
    spread_held_seconds: float = Field(
        default=0,
        ge=0,
        description="In a run with a measuring time, the requests held until the first replies go out over this long, "
        "each user's together at a moment that depends only on the user's number. Settling counts from the start of "
        "it. 0 sends them all at once, as a run without a measuring time does.",
    )
    pause_after_failure_seconds: float = Field(
        default=0,
        ge=0,
        description="After a failed request, that user's next request waits at least this long, and a skip of idle "
        "time leaves at least this much of the pause. With no pause, a server that fails every request at once is "
        "sent the rest of the loop at once.",
    )
    stop_on_length_refusal: bool = Field(
        default=False,
        description="When true, the first request the server refuses as too long for its context stops the run.",
    )
    set_hours: tuple[PositiveFloat, ...] = Field(
        description="Loop lengths, in hours, of the nested sets low concurrencies use."
    )
    longest_pass_seconds: float = Field(
        gt=0, description="Longest loop time one lane may have to replay."
    )

    rung_hours: float | None = Field(
        default=None,
        gt=0,
        description="When set, the loop is the dataset's rung of this length: the set whose end is nearest it. "
        "set_hours and longest_pass_seconds then play no part.",
    )

    def for_run(
        self,
        *,
        users: int,
        rung_hours: float | None,
        set_hours: float | None,
        longest_pass_seconds: float | None,
        measure_for_seconds: float | None,
        measure_wait_cap_seconds: float | None,
        first_token_wait_cap_seconds: float | None,
    ) -> LoopRules:
        """The rules for one run.

        The dataset's rung for this user count is the loop, where the dataset names one. The two loop settings
        (AIPERF_LOOP_SET_HOURS, AIPERF_LOOP_LONGEST_PASS_SECONDS) decide it for a dataset that names none.

        Raises:
            ValueError: a loop setting differs from the dataset's rung, which earlier asked for another rung.
        """
        updates: dict[str, Any] = {}
        if measure_for_seconds is not None:
            updates["measure_for_seconds"] = measure_for_seconds
        if measure_wait_cap_seconds is not None:
            updates["measure_wait_cap_seconds"] = measure_wait_cap_seconds
        if first_token_wait_cap_seconds is not None:
            updates["first_token_wait_cap_seconds"] = first_token_wait_cap_seconds
        if rung_hours is None:
            if set_hours is not None:
                updates["set_hours"] = (set_hours,)
            if longest_pass_seconds is not None:
                updates["longest_pass_seconds"] = longest_pass_seconds
            return self.model_copy(update=updates)

        # What the two settings had to be, worked out by hand, before the rung was read from the dataset.
        rung_pass_seconds = math.ceil(rung_hours * 3600 / users) + 1
        for name, given, derived in (
            ("AIPERF_LOOP_SET_HOURS", set_hours, rung_hours),
            (
                "AIPERF_LOOP_LONGEST_PASS_SECONDS",
                longest_pass_seconds,
                rung_pass_seconds,
            ),
        ):
            if given is not None and not math.isclose(given, derived, rel_tol=1e-6):
                raise ValueError(
                    f"{name}={given} differs from the {derived} the dataset's rungs.json gives for {users} "
                    f"users. Remove the setting: the rung is now read from the dataset."
                )
        return self.model_copy(update=updates | {"rung_hours": rung_hours})


class ScenarioSpec(AIPerfBaseModel):
    """Frozen declaration of a benchmark scenario's invariants."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    name: str = Field(description="Scenario identifier, e.g. 'inferencex-agentx-mvp'.")
    cli_defaults: dict[str, Any] = Field(
        default_factory=dict,
        description="Defaults for omitted CLI flags, applied before config conversion.",
    )
    environment_defaults: dict[str, dict[str, str | int | float | bool]] = Field(
        default_factory=dict,
        description="Runtime defaults grouped by Environment subsystem; explicit settings win.",
    )
    timing_mode: TimingMode = Field(
        description="Required timing mode for this scenario."
    )
    require_ignore_eos: bool = Field(
        description="Inject ignore_eos=true into extra_inputs; error on explicit false."
    )
    require_use_think_time_only: bool = Field(
        default=False,
        description="Force --use-think-time-only=true to exclude response time from inter-turn delays.",
    )
    require_streaming: bool = Field(
        default=False,
        description=(
            "Force --streaming=true (auto-enabled when unset; error on explicit "
            "--no-streaming). Streaming is required for the per-token latency "
            "metrics (TTFT, ITL) that are core to this benchmark; without it a "
            "run would silently report no first-token signal."
        ),
    )
    forbid_ignore_trace_delays: bool = Field(
        default=False,
        description=(
            "Reject --ignore-trace-delays. The scenario replays recorded trace "
            "timing; --ignore-trace-delays nulls every per-turn timestamp/delay "
            "in the loader, dispatching all turns back-to-back and falsifying the "
            "workload while the run would otherwise still report "
            "submission_valid=true."
        ),
    )
    require_request_records: bool = Field(
        default=False,
        description="Require the per-request file (export level records or raw): the run's figures are worked out "
        "from it.",
    )
    forbid_input_truncation: bool = Field(
        description=(
            "Reject client-side input-length truncation. Currently checks "
            "`--synthesis-max-isl` (which drops traces whose input length "
            "exceeds the cap)."
        )
    )
    require_loader: str | tuple[str, ...] = Field(
        description=(
            "Required loader plugin name (e.g. 'weka_trace'), or a tuple of "
            "equivalent loader names. The detected loader must match any one "
            "of them — useful when several loader plugins produce byte-identical "
            "data (e.g. file-based vs HF-hosted variants)."
        )
    )
    min_benchmark_duration_seconds: int = Field(
        gt=0, description="Floor on --benchmark-duration in seconds."
    )
    default_benchmark_duration_seconds: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Value auto-filled into --benchmark-duration when the user leaves "
            "it unset. Explicit user values are honored (subject to the "
            "min_benchmark_duration_seconds floor). None disables auto-fill."
        ),
    )
    default_trajectory_start_min_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Value auto-filled into --trajectory-start-min-ratio when the user "
            "leaves it unset. Explicit user values are honored. None disables "
            "auto-fill."
        ),
    )
    default_trajectory_start_max_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Value auto-filled into --trajectory-start-max-ratio when the user "
            "leaves it unset. Explicit user values are honored. None disables "
            "auto-fill."
        ),
    )
    inter_turn_delay_cap_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Hard ceiling for trace inter-turn delays in seconds. None disables.",
    )
    trace_idle_gap_cap_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Hard ceiling (seconds) for observed runtime idle time within each "
            "AgentX trajectory tree. The idle clock covers initial future work "
            "and restarts when the final in-flight request across the root and "
            "all descendant streams completes. Dataset timestamps are unchanged; "
            "request order, spawn/join dependencies, and replay barriers remain "
            "authoritative."
        ),
    )
    system_idle_gap_cap_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Hard ceiling in seconds for globally idle replay time. Pending "
            "request timers shift uniformly only when no request is active."
        ),
    )
    forbid_inter_turn_delay_cap: bool = Field(
        default=False,
        description=(
            "Reject inter_turn_delay_cap_seconds so the scenario preserves "
            "each trace's original inter-turn timing."
        ),
    )
    loop: LoopRules | None = Field(
        default=None,
        description="Space lanes evenly on one loop of the dataset's sessions, and "
        "measure one slice per lane, instead of sampling a random start per lane.",
    )
    require_cache_bust: CacheBustTarget | None = Field(
        default=None,
        description=(
            "When set, prompt.cache_bust.target must equal this value. "
            "Mismatch is rejected unless --unsafe-override is also set "
            "(which stamps submission_valid=false)."
        ),
    )
    minimum_profile_metric_coverage_ratio: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Minimum fraction of each duration-based profiling phase that must "
            "reach a TTFT, inter-token-latency, or parsed streaming content observation. A run that "
            "falls below the threshold exits non-zero and is not a valid scenario "
            "submission. None disables the post-run check."
        ),
    )
    record_capped_replies: bool = Field(
        default=False,
        description="Write each reply that reached max_tokens, with where it was cut off, its compression and the "
        "end of its text, to profile_export_capped_replies.jsonl.",
    )


class ScenarioViolation(AIPerfBaseModel):
    """A single conflict between user config and a locked scenario invariant."""

    flag: str = Field(
        description="The user-facing flag or config field that conflicts."
    )
    current_value: Any = Field(description="The value the user provided.")
    required_value: Any = Field(description="The value the scenario requires.")
    message: str = Field(description="Human-readable explanation of the conflict.")
    overridable: bool = Field(
        default=True,
        exclude=True,
        description="Whether --unsafe-override may downgrade this violation to a "
        "warning. False for configs that could hang the run, not just make it "
        "incomparable. Excluded from serialization.",
    )

    def __str__(self) -> str:
        return (
            f"{self.flag}: got {self.current_value!r}, "
            f"required {self.required_value!r} ({self.message})"
        )


class ScenarioOutcome(AIPerfBaseModel):
    """Result of applying a scenario lock against a resolved ``BenchmarkRun``.

    Produced by ``aiperf.common.scenario.apply_scenario`` and stored on
    ``run.resolved.scenario_outcome``. ``submission_valid`` is ``None`` when no
    scenario is set, ``True`` when all invariants are satisfied (after
    auto-fills), and ``False`` under ``--unsafe-override`` when violations were
    downgraded to warnings.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    scenario_name: str | None = Field(
        default=None,
        description="The applied scenario name, or None when no --scenario was set.",
    )
    applied_locks: list[str] = Field(
        default_factory=list,
        description="Short tags for each invariant lock that was applied "
        "(auto-filled or validated), e.g. 'timing_mode', 'streaming', "
        "'cache_bust'. Order reflects application order.",
    )
    violations: list[ScenarioViolation] = Field(
        default_factory=list,
        description="All scenario invariant conflicts collected in one pass. "
        "Non-empty only under --unsafe-override (otherwise a ScenarioLockError "
        "is raised).",
    )
    submission_valid: bool | None = Field(
        default=None,
        description="True when the scenario lock is satisfied, False under "
        "--unsafe-override with violations, None when no scenario is set.",
    )
    submission_invalid_reasons: list[str] = Field(
        default_factory=list,
        description="Short tags explaining why submission_valid is False "
        "(e.g. 'unsafe_override').",
    )


class ScenarioLockError(ValueError):
    """Raised when a scenario lock is violated and cannot proceed.

    By default the message suggests ``--unsafe-override``. Pass
    ``bypassable=False`` when the violations include hard locks that the
    override cannot downgrade (e.g. AgentX on a synthetic default dataset, or
    a profiling phase that could run forever).
    """

    def __init__(
        self,
        violations: list[ScenarioViolation],
        *,
        bypassable: bool = True,
    ) -> None:
        self.violations = violations
        self.bypassable = bypassable
        joined = "\n  - ".join(str(v) for v in violations)
        if bypassable:
            hint = (
                "Pass --unsafe-override to convert to warnings "
                "(run will be marked submission_valid=false)."
            )
        else:
            hint = "These violations cannot be bypassed with --unsafe-override."
            if any(v.flag == "--input-file (loader)" for v in violations):
                hint += (
                    " Provide --public-dataset (e.g. semianalysis_cc_traces_weka_062126) "
                    "or --hf-weka-dataset semianalysisai/cc-traces-weka-062126."
                )
        super().__init__(
            f"Scenario invariants violated ({len(violations)} conflict"
            f"{'s' if len(violations) != 1 else ''}):\n  - {joined}\n"
            f"{hint}"
        )


class EmptyTracePoolError(RuntimeError):
    """Raised when the loader produces 0 valid traces and the scenario requires a non-empty pool."""


class TrajectoryWarmupFailedError(RuntimeError):
    """Raised when WARMUP has terminal failures across trajectories and PROFILING cannot honestly start."""

    def __init__(self, failed_trace_ids: list[str]) -> None:
        self.failed_trace_ids = failed_trace_ids
        super().__init__(
            f"Trajectory warmup failed for {len(failed_trace_ids)} trace(s): "
            f"{', '.join(failed_trace_ids)}. Run aborted to preserve metrics integrity."
        )


class UnknownScenarioError(ValueError):
    """Raised when --scenario references a name not in the registry."""
