# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import Any

from pydantic import ConfigDict, Field, PositiveFloat

from aiperf.common.enums import CacheBustTarget
from aiperf.common.models import AIPerfBaseModel
from aiperf.plugin.enums import TimingMode


class DeadServerStop(AIPerfBaseModel):
    """When failed requests mean the server is dead, so the run stops. A request cut off by the client is not counted."""

    model_config = ConfigDict(frozen=True)

    failures_in_a_row: int = Field(
        ge=1,
        description="The run stops when more requests than this fail in a row, or more than "
        "failures_in_a_row_per_user times the users if that is larger.",
    )
    failures_in_a_row_per_user: int = Field(
        ge=0,
        description="Failures in a row allowed per user, so the limit grows with the run.",
    )
    min_failing_seconds: float = Field(
        default=0,
        ge=0,
        description="Neither rule stops the run until its condition has held this long: the failures in a row from "
        "first to last, or the span's failed share over its limit. So a server that refuses every request for a "
        "moment does not stop the run.",
    )
    span_seconds: float = Field(
        gt=0,
        description="The run also stops when too large a share of the requests that ended in a span this long failed.",
    )
    span_min_requests: int = Field(
        ge=1,
        description="Requests that must end in a span before it is judged, or span_min_requests_per_user times the "
        "users if that is larger.",
    )
    span_min_requests_per_user: int = Field(
        ge=0,
        description="Requests per user that must end in a span before it is judged, so that failing every request "
        "in flight at once, about 1.5 per user at most, cannot stop the run.",
    )
    span_failed_share: float = Field(
        gt=0,
        le=1,
        description="The share of a span's requests above which the run stops.",
    )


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
    measure_margin_seconds: float = Field(
        default=0,
        ge=0,
        description="Wall time between every lane's first reply and the start of measuring. What is sent in it is "
        "not measured: every lane sends its next request at once then, and a server may still be reading again the "
        "histories it dropped during the held start. AIPERF_LOOP_MEASURE_MARGIN_SECONDS overrides it.",
    )
    min_slice_seconds: float = Field(
        default=0,
        ge=0,
        description="Least loop time in each lane's slice, in runs with a measuring time. Where the lanes are closer "
        "together than this, a slice runs on past the next lanes' starts, to the fewest whole spacings that reach it. "
        "Each part of the loop is then in as many slices as any other.",
    )
    measure_for_seconds: float | None = Field(
        default=None,
        gt=0,
        description="When set, measuring lasts this long: then no new requests go out, and the requests in flight "
        "finish and count. Lanes that pass their slices sooner go on sending, unmeasured, until then.",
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
        description="When set, the longest wall time from the phase's first request to wait for the first replies. Past "
        "it, the run is stopped and written as an invalid submission. AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS overrides "
        "it; none waits as long as it takes.",
    )
    dead_server_stop: DeadServerStop | None = Field(
        default=None,
        description="When set, the run stops, as an invalid submission, once failed requests show the server is dead.",
    )
    pause_after_failure_seconds: float = Field(
        default=0,
        ge=0,
        description="After a failed request, that user's next request waits at least this long, and a skip of idle "
        "time leaves at least this much of the pause. With no pause, a server that fails every request at once is "
        "sent the rest of the loop at once.",
    )
    length_refusal_ends_session: bool = Field(
        default=True,
        description="When true, a session ends at the first request the server refuses as too long for its context, "
        "and its later turns are never sent. When false, that request is a failed request like any other: the "
        "session goes on, and every later turn is sent and counted.",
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

    def measures_for_a_set_time(self, users: int) -> bool:
        """Whether a run of this many users is measured for a set time, not to the end of every slice."""
        return self.measure_for_seconds is not None and users >= (
            self.measure_for_from_users or 0
        )

    def for_run(
        self,
        *,
        users: int,
        rung_hours: float | None,
        set_hours: float | None,
        longest_pass_seconds: float | None,
        measure_wait_cap_seconds: float | None,
        measure_margin_seconds: float | None = None,
    ) -> LoopRules:
        """The rules for one run.

        The dataset's rung for this user count is the loop, where the dataset names one. The two loop settings
        (AIPERF_LOOP_SET_HOURS, AIPERF_LOOP_LONGEST_PASS_SECONDS) decide it for a dataset that names none.

        Raises:
            ValueError: a loop setting differs from the dataset's rung, which earlier asked for another rung.
        """
        updates: dict[str, Any] = {}
        if measure_wait_cap_seconds is not None:
            updates["measure_wait_cap_seconds"] = measure_wait_cap_seconds
        if measure_margin_seconds is not None:
            updates["measure_margin_seconds"] = measure_margin_seconds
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
        description="Hard ceiling for trace inter-turn delays in seconds. None disables. With "
        "forbid_inter_turn_delay_cap, it is the scenario's own and a run may set no other.",
    )
    trace_idle_gap_cap_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Hard ceiling (seconds) for idle gaps within each root trace. For "
            "Weka, parent + subagent request-start timestamps are compressed "
            "per-trace before per-turn delays are derived. Takes precedence over "
            "inter_turn_delay_cap_seconds and supersedes use_think_time_only."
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
    forbid_trace_idle_gap_cap: bool = Field(
        default=False,
        description=(
            "Reject trace_idle_gap_cap_seconds so the scenario preserves each "
            "trace's original request timeline."
        ),
    )
    forbid_inter_turn_delay_cap: bool = Field(
        default=False,
        description=(
            "Reject inter_turn_delay_cap_seconds so the scenario preserves "
            "each trace's original inter-turn timing."
        ),
    )
    invalidating_settings: tuple[str, ...] = Field(
        default=(),
        description="Environment settings that shape the run: when it stops, what it sends, or how it is graded. "
        "A run that changes one from its default still runs, as an invalid submission.",
    )
    fixed_run_shape: bool = Field(
        default=False,
        description="Refuse settings that change what the scenario sends or when: a system prompt, request "
        "cancellation, a warmup phase, a concurrency ramp, and a request or session count.",
    )
    require_engine_metrics: bool = Field(
        default=False,
        description="Refuse to start when the serving engine's own metrics cannot be read: nothing in the run would "
        "then show whether the server uses speculative decoding. A run that declares it cannot give them "
        "(--server-cannot-report metrics) starts, and carries a flag.",
    )
    require_server_token_count: bool = Field(
        default=False,
        description="Require --use-server-token-count: the scenario's figures and checks compare replies with token "
        "counts a server recorded, so a count by the client's own tokenizer does not fit them.",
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
    run_checks: bool = Field(
        default=False,
        description="Run the end-of-run checks; a failed check stamps "
        "submission_valid=false.",
    )
    allowed_extra_inputs: tuple[str, ...] | None = Field(
        default=None,
        description="When set, the only request fields --extra-inputs may hold, besides the model's pinned sampling "
        "fields. The scenario and its dataset set every other field, such as how long each reply may run. None "
        "allows any field.",
    )
    allowed_endpoint_types: tuple[str, ...] = Field(
        default=(),
        description="When not empty, the only endpoint types the scenario runs on. Another type names its request "
        "fields differently, which the rules on extra inputs would not cover.",
    )
    model_settings_dir: str | None = Field(
        default=None,
        description="Folder, beside the scenario modules, of one settings file per model. When set, a model's "
        "sampling fields are sent on every request, and a run of a model with no file is not a valid submission.",
    )


class ScenarioViolation(AIPerfBaseModel):
    """A single conflict between user config and a locked scenario invariant."""

    flag: str = Field(
        description="The user-facing flag or config field that conflicts."
    )
    current_value: Any = Field(description="The value the user provided.")
    required_value: Any = Field(description="The value the scenario requires.")
    message: str = Field(description="Human-readable explanation of the conflict.")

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
    override cannot downgrade (e.g. AgentX on a synthetic default dataset).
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
            hint = (
                "These violations cannot be bypassed with --unsafe-override. "
                "Provide --public-dataset (e.g. semianalysis_cc_traces_weka_062126) "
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
