# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgenticReplayStrategy - trajectory-driven trace replay timing strategy.

Phase-aware timing strategy for the ``agentic_replay`` timing mode (spec §4.2).

Each trajectory is a wall-clock snapshot of a trace at a sampled instant t*
(by default 25-75% through the trace's recorded duration; the range is
configurable via ``trajectory_start_{min,max}_ratio`` and the
inferencex-agentx-mvp scenario widens it to 0-100%). Every stream (root + each
subagent chain) splits at t*: turns before t* are history, turns at/after t*
are profiled.

WARMUP: for every session active (mid-flight) at t*, replay its last request
before t* (turn ``next_turn_index - 1``) as a session start. The chat prefix
is rebuilt worker-side by ``UserSession.advance_turn``, and what it reproduces
is context-mode dependent: under ``DELTAS_WITH_RESPONSES`` (the weka mode)
it back-seeds the earlier turns so the warmup request carries the full prefix
and primes the server cache to the stream's state at t*; under
``DELTAS_WITHOUT_RESPONSES`` the prior turns are not seeded (live responses
aren't captured yet), so only that turn's delta is sent and the t* prefix is
not reproduced. This includes parents gated on a child join (they sent turn
n-1 before t* and resume at the join turn during PROFILING, so n-1 warms that
turn). Streams whose first request is at/after t* (``next_turn_index == 0``)
have nothing to warm. By default the priming
requests are SPREAD -- aligned globally on t* so every trajectory's t* lands
at the warmup end (see ``_execute_warmup``); ``--burst-phase-starts`` fires
them all at once instead. The phase exits via the standard
``SendingCompleteStopCondition`` plus ``grace_period_sec=inf`` semantics
already in CreditPhaseConfig (count-driven: every turn-n-1 must return).

Warmup-failure accumulation: terminal failures (``credit_return.error`` or
``credit_return.cancelled``) on a WARMUP credit's final turn are routed by
``CreditCallbackHandler`` into ``record_warmup_failure(trace_id)``. At
WARMUP teardown, ``PhaseRunner`` calls ``report_warmup_failures()`` which
raises ``TrajectoryWarmupFailedError`` if any failures were recorded. This
aborts PROFILING so steady-state metrics aren't silently biased by a
degraded trajectory pool.

PROFILING: each stream resumes at its first turn at/after t*
(``next_turn_index``). Default dispatch preserves the stream's recorded offset
from the replay boundary; ``--burst-phase-starts`` collapses each lane's first
eligible request to profiling-time 0. Accelerated cache warmup synthesizes a
new replay boundary at the warmup handoff and carries each live stream's
residual next-turn delay into profiling, so the handoff ramps instead of
firing every live stream at once. Subsequent turns honor trace inter-turn
``delay_ms`` from the original trace timeline. Gated parents fire their
join turn when blocking children complete. When a root session reaches its
final turn AND its whole tree (root + every descendant subagent) has drained,
its lane recycles: a fresh session (starting at turn 0) is spawned from the
next root drawn from the shared dataset sampler
(``TrajectorySource.next_recycle_conversation_id``), honoring the configured
``sampling_strategy`` -- there is no strategy-side FIFO recycle queue.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import Counter, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING

from msgspec.structs import replace as _struct_replace

from aiperf.common.constants import MILLIS_PER_SECOND, NANOS_PER_SECOND
from aiperf.common.enums import CacheBustTarget, CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models.loop_slice_times import (
    LoopRun,
    LoopSliceTimes,
    MeasuringWindow,
)
from aiperf.common.models.run_check_models import RunStop
from aiperf.common.redact import redact_string
from aiperf.common.scenario.base import TrajectoryWarmupFailedError
from aiperf.common.scenario.context_overflow import is_context_overflow_response
from aiperf.credit.structs import TurnToSend
from aiperf.timing.conversation_source import SampledSession
from aiperf.timing.dead_server_watch import DeadServerWatch
from aiperf.timing.replay_dependencies import ReplayResumeBoundary
from aiperf.timing.trajectory_source import (
    ConversationState,
    Trajectory,
    TrajectorySnapshot,
    TrajectorySource,
    _as_timestamp_ms,
)

_WARMUP_MAX_TOKENS = 1

if TYPE_CHECKING:
    from aiperf.common.loop_scheduler import LoopScheduler
    from aiperf.config.resolution.plan import BenchmarkRun
    from aiperf.credit.issuer import CreditIssuer
    from aiperf.credit.structs import Credit
    from aiperf.timing.branch_orchestrator import BranchOrchestrator
    from aiperf.timing.config import CreditPhaseConfig
    from aiperf.timing.conversation_source import ConversationSource
    from aiperf.timing.phase.lifecycle import PhaseLifecycle
    from aiperf.timing.phase.progress_tracker import PhaseProgressTracker
    from aiperf.timing.phase.stop_conditions import StopConditionChecker
    from aiperf.timing.session_tree import SessionTreeRegistry


class AgenticReplayStrategy(AIPerfLoggerMixin):
    """Phase-aware trajectory-driven trace replay timing strategy.

    Constructed fresh per phase by ``PhaseRunner``. Trajectory state survives
    the WARMUP -> PROFILING boundary because ``TrajectorySource`` is
    constructed once at TimingManager level and shared across phases.
    """

    def __init__(
        self,
        *,
        config: CreditPhaseConfig,
        conversation_source: ConversationSource,
        scheduler: LoopScheduler,
        stop_checker: StopConditionChecker,
        credit_issuer: CreditIssuer,
        lifecycle: PhaseLifecycle,
        run: BenchmarkRun | None = None,
        branch_orchestrator: BranchOrchestrator | None = None,
        session_tree_registry: SessionTreeRegistry | None = None,
        progress: PhaseProgressTracker | None = None,
        **kwargs,
    ) -> None:
        super().__init__(logger_name="AgenticReplayTiming")

        if config.phase not in (CreditPhase.WARMUP, CreditPhase.PROFILING):
            raise ValueError(
                "AgenticReplayStrategy requires phase WARMUP or PROFILING, "
                f"got {config.phase!r}"
            )
        if not isinstance(conversation_source, TrajectorySource):
            raise TypeError(
                "AgenticReplayStrategy requires TrajectorySource (got "
                f"{type(conversation_source).__name__}). Construct it once at "
                "TimingManager level and inject into both phase strategies."
            )

        self.config = config
        self.conversation_source: TrajectorySource = conversation_source
        self.scheduler = scheduler
        self.stop_checker = stop_checker
        self.credit_issuer = credit_issuer
        self.lifecycle = lifecycle
        self.branch_orchestrator = branch_orchestrator
        self._progress = progress
        # Per-tree session-slot ledger (agentic replay PROFILING only). When
        # present, a lane's session slot is held until its whole TREE drains
        # (root + every descendant), and recycle of the freed lane is driven by
        # the registry's drain callback (``_on_tree_drained``) rather than fired
        # synchronously on the root's final turn. None -> legacy per-root-credit
        # release + the rootless lane-credit / ``_rootless_lane_outstanding``
        # path below.
        self._session_tree_registry = session_tree_registry

        # Double-recycle guard, keyed on x_correlation_id (not trace_id): the
        # guard's intent is to catch the same final turn firing
        # handle_credit_return twice — a per-session property. trace_id-keying
        # spuriously tripped when two wrap-filled lanes finished the same
        # trace_id with distinct correlation_ids.
        self._in_flight_recycled: set[str] = set()
        # FIFO eviction order for _in_flight_recycled. The guard retains a
        # recycled correlation_id so a duplicate final-turn return (which would
        # double-recycle) still raises; unbounded that is one entry per recycled
        # session for the whole PROFILING phase. Cap the retained window (oldest
        # evicted first) so memory is bounded while the window still spans far
        # more than any realistic duplicate-delivery gap.
        self._recycle_guard_order: deque[str] = deque()
        self._recycle_guard_max_window = Environment.AGENTX.RECYCLE_GUARD_MAX_WINDOW
        # Lane multiplicity per trace_id, frozen at strategy init from the
        # trajectory list; used only for the wrap-fill cache-bust warning below.
        self._lanes_per_trace: Counter[str] = Counter(
            t.conversation_id for t in conversation_source.trajectories
        )
        self._failed_warmup_traces: list[str] = []
        cache_warmup_duration = getattr(
            config, "agentic_cache_warmup_duration_sec", None
        )
        self._cache_warmup_duration: float | None = (
            float(cache_warmup_duration)
            if isinstance(cache_warmup_duration, int | float)
            else None
        )
        self._baseline_warmup_returns: dict[str, Credit] = {}
        self._baseline_correlations: set[str] = set()
        self._accelerated_warmup_started = False
        self._handoff_credits: dict[str, Credit] = {}
        self._handoff_returned_at_ns: dict[str, int] = {}
        self._root_to_lane: dict[str, int] = {}

        # Cache-bust state. WARMUP and PROFILING construct distinct strategy
        # instances (PhaseRunner builds a fresh AgenticReplayStrategy per
        # phase), while the shared TrajectorySource keeps each sampled lane's
        # x_correlation_id stable across the phase boundary AND carries the
        # marker ledger across it. A session continuing into PROFILING reuses
        # the exact marker minted for it during WARMUP (see
        # ``_mint_marker_for_session``), so warmup turn k_i and profile turn
        # k_i+1 share the same marker within the continued session - the
        # KV-cache lineage warmup is meant to prime is preserved by identity,
        # not by replaying mint order. New sessions draw from the shared
        # ``recycle_pass`` counter, which never restarts, so a recycled
        # session's digest can never collide with a warmed one.
        ledger = conversation_source.cache_bust_ledger
        self._cache_bust_ledger = ledger
        self._recycle_pass: dict[str, int] = ledger.recycle_pass
        self._session_marker: dict[str, str | None] = ledger.session_marker
        self._correlation_to_lane: dict[str, int] = {}
        # Rootless lanes (root's turns all before t*; only background subagents
        # remain at PROFILING start) hold a lane credit in place of a root
        # credit. Track outstanding background children per lane so the credit
        # is released and the lane recycled into a fresh root once they drain,
        # instead of the lane going dark for the rest of the phase.
        self._rootless_lane_outstanding: dict[int, int] = {}
        self._lanes_in_slice: set[int] = set()
        self._first_measured: dict[int, tuple[str, int]] = {}
        self._last_stamp_ns = 0
        self._idle_skips: list[tuple[int, float]] = []
        # The measuring window: whether the phase's first requests are still going out, those still out, the lanes
        # whose first request failed, and when measuring started and stopped
        self.dispatching_first_requests = False
        self.first_requests_out: set[tuple[str, int]] = set()
        self.lanes_retrying_first_request: set[int | None] = set()
        self._retries_that_wait: set[tuple[str, int]] = set()
        self.first_replies_refused = 0
        self._warned_of_length_refusal = False
        self.phase_started_at: float | None = None
        self.first_replies_wall_ns: int | None = None
        self._margin_passed = False
        self.measuring_started_at: float | None = None
        self.measuring_started_wall_ns: int | None = None
        self.measured_window_ns: tuple[int, int] | None = None
        # When measuring ended and what ended it; the first ending counts
        self.measuring_ended: tuple[int, str] | None = None
        self.lanes_measured_to_stop: list[int] = []
        self.run_stop: RunStop | None = None
        self._stop_task: asyncio.Task | None = None
        self.early_slice_turns = 0
        self.early_slice_turns_by_lane: Counter[int] = Counter()
        self.measured_in_flight: dict[int, int] = {}
        self.lanes_scheduled_past: set[int] = set()
        self.late_measured_turns = 0
        self._dead_server_watch: DeadServerWatch | None = None
        self._is_loop = getattr(conversation_source, "is_loop", False) is True
        if self._is_loop and config.phase == CreditPhase.PROFILING:
            self._lanes_in_slice = set(range(len(conversation_source.trajectories)))
            if conversation_source.loop_rules.dead_server_stop is not None:
                self._dead_server_watch = DeadServerWatch(
                    conversation_source.loop_rules.dead_server_stop,
                    users=len(conversation_source.trajectories),
                )
            if conversation_source.loop_rules.measure_after_first_replies:
                self.dispatching_first_requests = True
                credit_issuer.replay_gate.hold(self._sent_at_start)
            credit_issuer.set_turn_annotator(self._annotate_loop_turn)
        self._cache_bust_target: CacheBustTarget = (
            run.cfg.get_cache_bust_target() if run is not None else CacheBustTarget.NONE
        )
        self._benchmark_id: str = run.benchmark_id if run is not None else "unknown"
        # ``--burst-phase-starts`` (BasePhaseConfig.burst_phase_starts on the
        # profiling phase). Default False: the WARMUP and PROFILING phase starts
        # are SPREAD by each request's recorded offset from t* (warmup globally
        # t*-aligned, profiling preserving each lane's leading gap). When True,
        # both phase starts collapse into synchronized bursts. Governs ONLY the
        # two phase-start dispatch patterns; the rest of replay timing is
        # faithful regardless. ``is True`` guards MagicMock/None test configs ->
        # default (spread).
        profiling_phase = None
        if run is not None:
            phases = run.cfg.get_profiling_phases()
            profiling_phase = phases[0] if phases else None
        # Holding for first replies sends every lane's first request at once
        self._burst_phase_starts: bool = (
            getattr(profiling_phase, "burst_phase_starts", False) is True
            or self.dispatching_first_requests
        )
        system_idle_cap_s = getattr(
            profiling_phase, "system_idle_gap_cap_seconds", None
        )
        self._system_idle_gap_cap_seconds: float | None = (
            float(system_idle_cap_s)
            if isinstance(system_idle_cap_s, int | float)
            else None
        )
        self._system_idle_jump_count = 0
        self._system_idle_seconds_skipped = 0.0
        self._system_idle_started_at: float | None = None
        self._last_failure_at: float | None = None
        self._lane_failed_at: dict[int, float] = {}
        self._server_has_replied = False
        if self._system_idle_gap_cap_seconds is not None:
            self.scheduler.set_drain_observer(self.enforce_system_idle_cap)
        # Idle-gap cap (ms) for the t* boundary the load-time warp can't see (t*
        # is the sampling instant, not a request). Consumed two ways:
        #   - WARMUP: clamps each warmup lead so priming doesn't start hours
        #     early (``_capped_warmup_lead_ms``); priming spacing is meaningless.
        #   - PROFILING: a single uniform shift caps the leading idle (t* ->
        #     earliest stream) while preserving recorded inter-stream spacing
        #     (``_leading_idle_shift_ms``); a per-stream clamp would collapse
        #     every idle subagent onto t=cap.
        # None when no cap is set (raw faithful timing -- the user's choice).
        # v2: trace_idle_gap_cap_seconds lives on the (file) dataset config.
        default_dataset = run.cfg.get_default_dataset() if run is not None else None
        idle_cap_s = getattr(default_dataset, "trace_idle_gap_cap_seconds", None)
        self._phase_offset_cap_ms: float | None = (
            idle_cap_s * MILLIS_PER_SECOND
            if isinstance(idle_cap_s, int | float)
            else None
        )

        # Wrap-fill + cache_bust=NONE produces byte-identical traffic across
        # shared-trace lanes. agentx-mvp auto-locks cache_bust=first_turn_prefix
        # so this never fires there; ad-hoc agentic-replay with cache_bust
        # explicitly off gets a loud heads-up.
        wrap_fill_active = any(count > 1 for count in self._lanes_per_trace.values())
        if wrap_fill_active and self._cache_bust_target == CacheBustTarget.NONE:
            self.warning(
                "Wrap-fill active (%d distinct trace_ids fanned across %d "
                "lanes) with cache_bust.target=NONE: per-lane traffic will "
                "be byte-identical. Set cache_bust.target=first_turn_prefix "
                "(or another non-NONE target) for distinct shared-trace "
                "replays.",
                len(self._lanes_per_trace),
                sum(self._lanes_per_trace.values()),
            )

    @property
    def _has_tree_registry(self) -> bool:
        """True when per-tree session-slot accounting is engaged.

        PROFILING always engages it; an accelerated cache-pressure WARMUP also
        engages it because it opens trees and spawns descendants during WARMUP.
        """
        return self._session_tree_registry is not None and (
            self.config.phase == CreditPhase.PROFILING
            or self._cache_warmup_duration is not None
        )

    @property
    def wants_returns_after_sending_complete(self) -> bool:
        """Pressure warmup returns must be observed to build the handoff state."""
        return (
            self.config.phase == CreditPhase.WARMUP
            and self._cache_warmup_duration is not None
        )

    @property
    def allows_pending_branch_handoff_after_sending_complete(self) -> bool:
        """Pressure warmup preserves paused DAG branches for profiling handoff, and
        a finished loop leaves them paused, as nothing after it is measured."""
        return self.wants_returns_after_sending_complete or self.lifecycle.loop_finished

    def _lane_root_corr(self, snapshot: TrajectorySnapshot) -> str | None:
        """Tree-root id shared by every stream of a snapshot lane.

        All states of one snapshot lane carry the same ``root_correlation_id``
        (the snapshot's synthetic parent_corr -- the root state's own id when a
        root is present, or the shared parent of the background subagents when
        rootless). Falls back to a state's x_correlation_id for snapshots built
        without the field (older fixtures)."""
        return (
            next(
                (
                    state.root_correlation_id
                    for state in snapshot.states
                    if state.root_correlation_id is not None
                ),
                None,
            )
            or next(
                (
                    state.x_correlation_id
                    for state in snapshot.states
                    if state.agent_depth == 0
                ),
                None,
            )
            or next(
                (
                    state.parent_correlation_id
                    for state in snapshot.states
                    if state.parent_correlation_id is not None
                ),
                None,
            )
            or next(
                (state.x_correlation_id for state in snapshot.states),
                None,
            )
        )

    def _seed_trajectory_replay_prefix(self, trajectory: Trajectory) -> None:
        """Seed the exact completed history before a resumed phase dispatches."""
        if trajectory.snapshot is None:
            root_correlation_id = trajectory.x_correlation_id
            boundaries = (
                ReplayResumeBoundary(
                    trajectory.conversation_id, trajectory.start_turn_index + 1
                ),
            )
        else:
            root_correlation_id = self._lane_root_corr(trajectory.snapshot)
            boundaries = trajectory.snapshot.replay_resume_boundaries
        if root_correlation_id is not None:
            self.credit_issuer.replay_gate.seed_completed_prefixes(
                root_correlation_id, boundaries
            )

    def _on_tree_drained(self, root_corr: str, phase: CreditPhase | int) -> None:
        """Registry drain callback: a session tree fully drained and freed its
        slot, so recycle its lane into a fresh root.

        Fired synchronously from the registry when the last of a tree's root +
        descendants completes. Maps the tree root to its lane and schedules the
        (async) recycle on the loop scheduler so it runs after the current
        return finishes and is cancelled cleanly at phase teardown. The slot was
        already released by the registry, so the recycled root's acquire keeps
        occupancy at exactly the configured concurrency.
        """
        self.credit_issuer.replay_gate.close_root(root_corr)
        if self.branch_orchestrator is not None:
            self.branch_orchestrator.close_replay_root(root_corr)
        lane = self._correlation_to_lane.pop(root_corr, None)
        self._session_marker.pop(root_corr, None)
        self._root_to_lane.pop(root_corr, None)
        if lane is None:
            self.warning(
                lambda: (
                    f"Tree {root_corr!r} drained but has no lane mapping; cannot "
                    "recycle (bookkeeping invariant violated)."
                )
            )
            return
        self.scheduler.schedule_later(
            self._pause_left(lane), self._dispatch_recycled_on_lane(lane)
        )

    async def setup_phase(self) -> None:
        """Phase-specific async setup.

        WARMUP: nothing - trajectories already built by TrajectorySource at
        TimingManager construction time.

        PROFILING: register the per-tree drain callback (when engaged) so a
        drained lane recycles into a fresh root. Recycle otherwise draws the
        next root directly from the shared dataset sampler
        (``TrajectorySource.next_recycle_conversation_id``), so it honours the
        dataset's ``sampling_strategy`` and reuses every root about equally --
        no strategy-side recycle queue to keep in sync.
        """
        if self._has_tree_registry:
            self._session_tree_registry.set_drain_callback(self._on_tree_drained)
        if self.config.phase == CreditPhase.PROFILING:
            for trajectory in self.conversation_source.trajectories:
                self._seed_trajectory_replay_prefix(trajectory)
            self.credit_issuer.replay_gate.activate()
            if not self.conversation_source.trajectories:
                raise RuntimeError(
                    "AgenticReplayStrategy PROFILING setup: trajectories empty. "
                    "WARMUP must complete with at least one trajectory before "
                    "PROFILING can start. Check loader output and warmup failures."
                )
            self.info(
                f"PROFILING setup: {len(self.conversation_source.trajectories)} "
                "trajectory lanes; recycle draws roots from the dataset sampler"
            )
            rootless, gated = self._lane_credit_lane_counts()
            if rootless or gated:
                self.info(
                    f"PROFILING: {rootless} rootless + {gated} gated-parent lanes "
                    f"of {len(self.conversation_source.trajectories)} dispatch no "
                    f"root credit at start and hold a lane credit instead (so they "
                    f"still count toward concurrency); rootless lanes recycle into a "
                    f"fresh root once their background subagents drain"
                )

    async def execute_phase(self) -> None:
        """Dispatch initial credits for the phase."""
        if self.config.phase == CreditPhase.WARMUP:
            await self._execute_warmup()
        else:
            await self._execute_profiling()
        self.enforce_system_idle_cap()

    def enforce_system_idle_cap(self, in_flight_requests: int | None = None) -> None:
        """Bound true system-idle time without changing an individual trace."""
        if self._system_idle_gap_cap_seconds is None:
            return
        # Accelerated warmup owns a scheduler timer that marks its duration
        # cutoff. That control timer is not a pending request and must not be
        # pulled forward by the replay idle guard.
        if self._accelerated_warmup_started:
            return
        # Credit returns start a new idle interval. Scheduler-drain callbacks
        # recheck the same interval after a scheduled turn is barrier-retained.
        follows_request_return = in_flight_requests is not None
        if in_flight_requests is None:
            if self._progress is None:
                return
            in_flight_requests = self._progress.in_flight
        if in_flight_requests > 0:
            self._system_idle_started_at = None
            return
        now = time.monotonic()
        if follows_request_return or self._system_idle_started_at is None:
            self._system_idle_started_at = now
        if self.scheduler.running_count > 0:
            return

        idle_elapsed = max(0.0, now - self._system_idle_started_at)
        remaining_idle_budget = max(
            0.0,
            self._system_idle_gap_cap_seconds - idle_elapsed,
            self._pause_left(None),
        )

        shifted = self.scheduler.cap_pending_delay(remaining_idle_budget)
        if shifted <= 0:
            return
        self._system_idle_jump_count += 1
        self._system_idle_seconds_skipped += shifted
        # A skip made once sending has stopped is after the window, so it is not set against it. Its stamp could
        # otherwise share the instant the run limit ended the window, and be read as inside.
        if self.lifecycle.is_sending_complete is True:
            self.info(f"Idle skip: {shifted:.3f} s, after sending stopped")
            return
        wall_ns = self._stamp_ns()
        self._idle_skips.append((wall_ns, shifted))
        self.info(f"Idle skip: {shifted:.3f} s at wall {wall_ns} ns")

    def _pause_left(self, lane: int | None) -> float:
        """Seconds left of the loop's pause after a failed request: that lane's last, or with no lane, anyone's.

        A lane waits it out before its next request, and a skip of idle time leaves it. With no pause, a server that
        fails every request at once is never seen with a request in flight, and the rest of the loop goes out as
        fast as it can be refused.
        """
        failed_at = (
            self._last_failure_at if lane is None else self._lane_failed_at.get(lane)
        )
        if failed_at is None:
            return 0.0
        pause = self.conversation_source.loop_rules.pause_after_failure_seconds
        return max(0.0, failed_at + pause - time.monotonic())

    def _capped_warmup_lead_ms(self, lead_ms: float) -> float:
        """Clamp a WARMUP lead (t* - the warmed turn) to the idle-gap cap.

        Warmup is a cache-priming pass, not faithful replay: warming a stream
        that last fired hours before t* that far ahead would make the warmup
        phase itself take hours. Clamping each lead bounds the priming window
        to the cap; the relative timing among warmup requests carries no replay
        meaning (each primes its own session, all converge at t*), so an
        independent per-lead clamp is fine here. No-op when no cap is set.

        PROFILING dispatch offsets are NOT clamped this way -- see
        :meth:`_leading_idle_shift_ms`.
        """
        if self._phase_offset_cap_ms is not None:
            return min(lead_ms, self._phase_offset_cap_ms)
        return lead_ms

    def _leading_idle_shift_ms(self, offsets: Iterable[float]) -> float:
        """Excess to subtract UNIFORMLY from every PROFILING dispatch offset so
        a trajectory's leading idle (t* -> its earliest post-t* request) is
        capped to the idle-gap cap.

        The idle-gap warp (applied at load time across ALL of a trace's request
        timestamps) already bounds every inter-request gap to the cap, so the
        dispatch offsets carry faithful relative spacing. The ONE gap the warp
        cannot see is t* -> first request: t* is the trajectory sampling
        instant, not a request. A single uniform shift caps that leading gap
        while keeping every stream's recorded offset relative to the others
        intact -- unlike a per-stream ``min(offset, cap)`` clamp, which collapses
        every offset above the cap onto it, firing every idle subagent at the
        same instant.

        Returns 0 when no cap is set or the leading idle is already within it.
        """
        if self._phase_offset_cap_ms is None:
            return 0.0
        present = [o for o in offsets if o is not None]
        if not present:
            return 0.0
        return max(0.0, min(present) - self._phase_offset_cap_ms)

    async def _execute_warmup(self) -> None:
        """Warm turn n-1 of every session active (mid-flight) at t*.

        Pass 1 prepares a warmup credit for every active session and records
        its lead delta (how long before that trajectory's t* the warmed
        request fired). Pass 2 dispatches them. Lane registration and marker
        minting happen synchronously in pass 1 regardless of dispatch timing.

        Every session mid-flight at t* is warmed at its last request before t*,
        priming the server cache to its t* state. This INCLUDES a parent gated
        on a child join: it sent turn n-1 before t* and resumes at the join
        turn n during PROFILING, so warming n-1 primes that join turn's prefix.
        Streams whose first request is at/after t* (``warmup_turn_index is
        None``) have nothing to warm.

        Dispatch timing:
          - Default (spread): aligned GLOBALLY across all trajectories so every
            trajectory's t* lands at the same moment (the warmup end). A
            request that fired ``lead`` ms before its t* dispatches at
            ``max_lead - lead`` (max_lead over ALL warmup requests): the one
            furthest before its t* fires at warmup-time 0, requests closer to
            their t* fire later, total spread = ``max_lead - min_lead``.
            ``mark_sending_complete`` is skipped (the deferred dispatches must
            not be refused early); the count path drives completion once the
            last scheduled dispatch fires, and warmup has no duration timeout
            to cancel the spread.
          - ``--burst-phase-starts``: all warmup credits fire at once.
        """
        warmup_total_count = self.conversation_source.warmup_credit_count
        self.info(
            f"WARMUP execute: dispatching {warmup_total_count} trajectory credits"
        )
        spread = not self._burst_phase_starts

        # Pass 1: register lane + mint marker + build the turn for every active
        # session. ``lead_ms`` = how long before that trajectory's t* the warmed
        # request fired (None for timestamp-less lanes / missing timestamps).
        prepared: list[tuple[TurnToSend, float | None]] = []
        for lane, trajectory in enumerate(self.conversation_source.trajectories):
            if trajectory.snapshot is None:
                session = self.conversation_source.session_for(trajectory)
                self._correlation_to_lane[session.x_correlation_id] = lane
                self._mint_marker_for_session(
                    session.effective_root_correlation_id,
                    trajectory.conversation_id,
                    lane,
                )
                turn = self._build_turn_for_session(
                    session, trajectory.start_turn_index
                )
                prepared.append((turn, None))
                self._baseline_correlations.add(turn.x_correlation_id)
                self._root_to_lane[turn.effective_root_correlation_id] = lane
                continue

            t_star_ms = trajectory.snapshot.t_star_ms
            for state in trajectory.snapshot.states:
                warm_index = state.warmup_turn_index
                if warm_index is None:
                    continue
                session = self.conversation_source.session_for_state(state)
                self._correlation_to_lane[session.x_correlation_id] = lane
                self._mint_marker_for_session(
                    session.effective_root_correlation_id, state.conversation_id, lane
                )
                turn = self._build_turn_for_session(session, warm_index)
                lead_ms: float | None = None
                if spread:
                    meta = self.conversation_source.get_metadata(state.conversation_id)
                    warm_ts = _as_timestamp_ms(
                        getattr(meta.turns[warm_index], "timestamp_ms", None)
                    )
                    if warm_ts is not None:
                        lead_ms = self._capped_warmup_lead_ms(t_star_ms - warm_ts)
                prepared.append((turn, lead_ms))
                self._baseline_correlations.add(turn.x_correlation_id)
                self._root_to_lane[turn.effective_root_correlation_id] = lane

        # Nothing to warm: every lane's first request is at/after t* (no turn
        # precedes t*), so no warmup credit will dispatch. The count path that
        # normally drives completion is triggered by credit dispatch/return, so
        # with zero credits it would never fire and the warmup phase would hang
        # waiting on a barrier sized to concurrency. Finalize immediately.
        if not prepared:
            if self._cache_warmup_duration is not None:
                # No baseline priming to wait for; jump straight to the
                # accelerated cache-pressure substage.
                await self._start_accelerated_warmup()
                return
            self.info("WARMUP execute: no requests precede t*; nothing to warm")
            self.credit_issuer.signal_sending_complete()
            return

        # Pass 2: dispatch.
        if not spread:
            self.info(
                "WARMUP burst: dispatching all warmup requests at once (spread 0.0s)"
            )
            for turn, _ in prepared:
                await self.credit_issuer.issue_credit(turn)
            await self._finish_initial_warmup_dispatch()
            return

        # Global t*-alignment: a request that fired ``lead`` before its t*
        # dispatches at ``max_lead - lead`` so every trajectory's t* lands at
        # the same instant (warmup-time ``max_lead``); the furthest-before-t*
        # request fires at 0. Do NOT mark sending complete -- the count path
        # finalizes once the last scheduled dispatch fires.
        leads = [d for _, d in prepared if d is not None]
        max_lead_ms = max(leads, default=0.0)
        spread_s = (max_lead_ms - min(leads, default=0.0)) / MILLIS_PER_SECOND
        self.info(
            f"WARMUP spread: {spread_s:.1f}s ramp aligning {len(leads)} request(s) "
            f"on t* (earliest fires at 0, last at {spread_s:.1f}s)"
        )
        for turn, lead_ms in prepared:
            offset_s = (
                (max_lead_ms - lead_ms) / MILLIS_PER_SECOND
                if lead_ms is not None
                else 0.0
            )
            if offset_s > 0:
                self.scheduler.schedule_later(
                    offset_s, self.credit_issuer.issue_credit(turn)
                )
            else:
                await self.credit_issuer.issue_credit(turn)

    async def _finish_initial_warmup_dispatch(self) -> None:
        """Mark sending complete for burst warmup with no cache-pressure stage.

        When a cache-pressure duration is set the accelerated substage is driven
        by baseline credit returns (``_handle_warmup_return``), so there is
        nothing to finalize here in that case.
        """
        if (
            self._cache_warmup_duration is None
            and not self.lifecycle.is_sending_complete
        ):
            self.lifecycle.mark_sending_complete()

    async def _start_accelerated_warmup(self) -> None:
        """Continue the sampled trajectories under compressed warmup traffic."""
        if self._accelerated_warmup_started:
            return
        assert self._cache_warmup_duration is not None
        self._accelerated_warmup_started = True
        self.credit_issuer.set_max_tokens_override(_WARMUP_MAX_TOKENS)
        for trajectory in self.conversation_source.trajectories:
            self._seed_trajectory_replay_prefix(trajectory)
        self.credit_issuer.replay_gate.activate()
        self.info(
            "WARMUP cache pressure: replaying live trajectories for "
            f"{self._cache_warmup_duration:.1f}s with zero idle delay and "
            f"max_tokens={_WARMUP_MAX_TOKENS}"
        )
        if self.branch_orchestrator is not None:
            self.branch_orchestrator.start_accelerated_warmup()
        self.scheduler.schedule_later(
            self._cache_warmup_duration,
            self._finish_accelerated_warmup(),
        )
        results = await asyncio.gather(
            *(
                self._dispatch_accelerated_trajectory(trajectory, lane)
                for lane, trajectory in enumerate(self.conversation_source.trajectories)
            ),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise errors[0]

    async def _finish_accelerated_warmup(self) -> None:
        """Stop new pressure traffic and let all issued requests drain."""
        self.info("WARMUP cache pressure duration reached; draining requests")
        self.credit_issuer.replay_gate.pause_releases()
        self.credit_issuer.mark_sending_complete()

    async def _dispatch_accelerated_trajectory(
        self, trajectory: Trajectory, lane: int
    ) -> None:
        """Dispatch one lane from its post-snapshot state without idle delays."""
        if trajectory.snapshot is None:
            session = self.conversation_source.session_for(trajectory)
            resume_index = trajectory.start_turn_index + 1
            turn = self._build_turn_for_session(session, resume_index)
            turn = _struct_replace(turn, is_session_start=False)
            self._correlation_to_lane[turn.x_correlation_id] = lane
            self._root_to_lane[turn.effective_root_correlation_id] = lane
            await self.credit_issuer.issue_credit(turn)
            return

        snapshot = trajectory.snapshot
        for state in snapshot.states:
            self._correlation_to_lane[state.x_correlation_id] = lane
            self._root_to_lane[state.root_correlation_id or state.x_correlation_id] = (
                lane
            )
            self._mint_marker_for_session(
                state.root_correlation_id or state.x_correlation_id,
                state.conversation_id,
                lane,
            )

        if self.branch_orchestrator is not None:
            self.branch_orchestrator.seed_snapshot(
                snapshot.states,
                cache_bust_markers=self._session_marker,
            )

        dispatchable = [
            state for state in snapshot.states if not state.waiting_on_children
        ]
        has_baseline_root = any(
            state.agent_depth == 0
            and state.x_correlation_id in self._baseline_correlations
            for state in snapshot.states
        )
        has_dispatchable_root = any(state.agent_depth == 0 for state in dispatchable)
        if dispatchable and not has_baseline_root and not has_dispatchable_root:
            root_correlation_id = self._lane_root_corr(snapshot)
            if root_correlation_id is not None:
                self._correlation_to_lane[root_correlation_id] = lane
            await self.credit_issuer.acquire_lane_credit(
                root_correlation_id,
                root_pending=any(state.agent_depth == 0 for state in snapshot.states),
            )

        for state in dispatchable:
            session = self.conversation_source.session_for_state(state)
            turn = self._build_turn_for_session(session, state.next_turn_index)
            turn = _struct_replace(
                turn,
                is_session_start=(
                    state.agent_depth == 0
                    and state.x_correlation_id not in self._baseline_correlations
                ),
            )
            await self.credit_issuer.issue_credit(turn)

    def _lane_of(self, root_correlation_id: str, x_correlation_id: str) -> int | None:
        lane = self._root_to_lane.get(root_correlation_id)
        return self._correlation_to_lane.get(x_correlation_id) if lane is None else lane

    def _sent_at_start(self, turn: TurnToSend) -> bool:
        """Let the phase's first requests through the hold, noting each as still out. A lane whose first request
        failed has every request let through, so subagents its next root request waits on can run, and that root
        request becomes its first. A turn that waits for another session's request is nobody's first request."""
        lane = self._lane_of(turn.effective_root_correlation_id, turn.x_correlation_id)
        ready = self.credit_issuer.replay_gate.is_ready(turn)
        if lane in self.lanes_retrying_first_request:
            if turn.agent_depth == 0:
                request = (turn.x_correlation_id, turn.turn_index)
                if ready:
                    self.lanes_retrying_first_request.discard(lane)
                else:
                    # Its subagents go on being let through, until it has gone out and come back.
                    self._retries_that_wait.add(request)
                self.first_requests_out.add(request)
            return True
        if not (self.dispatching_first_requests and turn.is_session_start and ready):
            return False
        self.first_requests_out.add((turn.x_correlation_id, turn.turn_index))
        return True

    def _release_turns_that_wait_for(self, credit: Credit, *, failed: bool) -> None:
        """Send the turns that waited for this request. After a failed one they wait out the lane's pause first, as any
        next request of the lane does."""
        gate = self.credit_issuer.replay_gate
        pause_s = 0.0
        if failed and gate.is_awaited(credit):
            lane = self._lane_of(credit.effective_root_correlation_id, credit.x_correlation_id)  # fmt: skip
            pause_s = self._pause_left(lane) if lane is not None else 0.0
        if pause_s == 0:
            gate.complete(credit)
            return

        async def complete() -> None:
            gate.complete(credit)

        self.scheduler.schedule_later(pause_s, complete())

    def _first_request_back(
        self, credit: Credit, failed: bool, error: str | None
    ) -> None:
        """Note that a first request has come back, and end the start once no other is out."""
        request = (credit.x_correlation_id, credit.turn_index)
        lane = self._lane_of(credit.effective_root_correlation_id, credit.x_correlation_id)  # fmt: skip
        self.first_requests_out.discard(request)
        if request in self._retries_that_wait:
            self._retries_that_wait.discard(request)
            self.lanes_retrying_first_request.discard(lane)
        if failed:
            self._first_request_failed(lane, error)
        self._release_if_first_requests_back()

    def _first_request_failed(self, lane: int | None, error: str | None) -> None:
        """Let the lane's requests through the hold until its next root request is sent, and send its turns that
        were queued before the failure. Its next root request may wait on one of them, and would otherwise wait
        until the limit on first replies.

        A first request the server refused as too long, in a loop that sends the session's later turns all the
        same, is the lane's first reply: the server answered it. Sending its next turn in its place would send
        one refused turn after another, a lane that begins in a long session past the server's context holding
        every other lane until it is through, and none of those turns would be measured.
        """
        rules = self.conversation_source.loop_rules
        if not rules.length_refusal_ends_session and is_context_overflow_response(
            body=error
        ):
            self.first_replies_refused += 1
            self.info(
                f"Loop: the first request of lane {lane} was refused as too long for the server's context; that is "
                f"its first reply, and its later turns are measured"
            )
            return
        if lane is None:
            # A request that belongs to no lane has no next request to wait for: waiting would hold the start.
            self.warning("Loop: a first request that failed belongs to no lane")
            return
        self.lanes_retrying_first_request.add(lane)
        self.warning(
            f"Loop: the first request of lane {lane} failed; its next request goes out as its first"
        )
        for send in self.credit_issuer.replay_gate.release_where(
            lambda held: (
                self._lane_of(held.effective_root_correlation_id, held.x_correlation_id)
                == lane
            )
        ):
            self.scheduler.execute_async(send())

    def _refused_first_replies(self) -> str:
        """What the line that opens measuring says of first requests the server refused as too long."""
        refused = self.first_replies_refused
        return f" ({refused} of them a refusal for length)" if refused else ""

    def _release_if_first_requests_back(self) -> None:
        """Once every lane has had its first reply, start measuring and send the turns held until then."""
        if (
            self.dispatching_first_requests
            or self.first_requests_out
            or self.lanes_retrying_first_request
            # A limit on the run ended sending first: nothing is measured. The gate refused the held turns when
            # sending stopped, and a limit that was reached a moment ago is about to stop it.
            or self.lifecycle.is_sending_complete
            or self.measuring_ended is not None
            or not self.stop_checker.can_send_any_turn()
        ):
            return
        held = self.credit_issuer.replay_gate.release()
        self.info(
            f"Loop: every lane has had its first reply{self._refused_first_replies()}, "
            f"{time.monotonic() - self.phase_started_at:.0f} s into the phase; sending the {len(held)} turns held "
            f"until then"
        )
        self._measuring()
        for send in held:
            self.scheduler.execute_async(send())

    def _annotate_loop_turn(self, turn: TurnToSend) -> TurnToSend:
        """Stamp a turn with its lane and slice, and with what a refusal for length does to its session."""
        turn = self._mark_outside_slice(turn)
        if self.conversation_source.loop_rules.length_refusal_ends_session:
            return turn
        return _struct_replace(turn, length_refusal_ends_session=False)

    def _mark_outside_slice(self, turn: TurnToSend) -> TurnToSend:
        """Stamp a turn with the lane that sends it, and flag one outside that lane's slice, so metrics leave it
        out."""
        source = self.conversation_source
        lane = self._lane_of(turn.effective_root_correlation_id, turn.x_correlation_id)
        timestamp_ms = source.turn_timestamp_ms(turn.conversation_id, turn.turn_index)
        if lane is None or timestamp_ms is None:
            self.warning(
                f"No loop place for {turn.conversation_id!r}; not measuring it."
            )
            return _struct_replace(turn, outside_slice=True, lane=lane)
        if self.phase_started_at is None:
            self.phase_started_at = time.monotonic()
            if (
                self.dispatching_first_requests
                and (wait_cap := source.loop_rules.measure_wait_cap_seconds) is not None
            ):
                asyncio.get_running_loop().call_later(
                    wait_cap, self._end_if_not_settled
                )
        measurable = source.in_slice(lane, timestamp_ms)
        if measurable and not self._measuring():
            self.early_slice_turns += 1
            self.early_slice_turns_by_lane[lane] += 1
        elif measurable:
            self._first_measured.setdefault(
                lane, (turn.conversation_id, turn.turn_index)
            )
            self.measured_in_flight[lane] = self.measured_in_flight.get(lane, 0) + 1
            if lane not in self._lanes_in_slice:
                self.late_measured_turns += 1
            return _struct_replace(turn, slice_lane=lane, lane=lane)
        if source.past_slice(lane, timestamp_ms):
            self.lanes_scheduled_past.add(lane)
            self.finish_lane_if_done(lane)
        return _struct_replace(turn, outside_slice=True, lane=lane)

    def _measuring(self) -> bool:
        """Whether measuring has started: the loop's margin after every lane has had a successful first reply, where
        the loop asks for that. Logs when it starts and, where the loop sets a time for a run this size, schedules
        the stop."""
        if self.measuring_started_at is not None:
            return True
        if (
            self.dispatching_first_requests
            or self.first_requests_out
            or self.lanes_retrying_first_request
        ):
            return False
        # A first reply that comes back after sending stopped starts no measuring: nothing is left to measure.
        if self.measuring_ended is not None or self.lifecycle.is_sending_complete:
            return False
        rules = self.conversation_source.loop_rules
        if self._in_margin(rules.measure_margin_seconds):
            return False
        # A limit on the run that was reached as the margin ended is about to stop the sending.
        if not self.stop_checker.can_send_any_turn():
            return False
        self.measuring_started_at = time.monotonic()
        self.measuring_started_wall_ns = self._stamp_ns()
        if rules.measure_for_seconds is None:
            measuring_until = "until every slice is done"
        elif not self._measures_for_a_set_time():
            measuring_until = f"until every slice is done (fewer than {rules.measure_for_from_users} users)"
        else:
            measuring_until = f"for {rules.measure_for_seconds:.0f} s"
            asyncio.get_running_loop().call_later(
                rules.measure_for_seconds, self._stop_measuring
            )
        self.info(
            f"Loop: measuring starts {self.measuring_started_at - self.phase_started_at:.0f} s into the phase, "
            f"{measuring_until}"
        )
        return True

    def _measured_no_slice_turn(self) -> bool:
        """Whether every slice turn the run has sent went out before measuring started."""
        if self._first_measured:
            return False
        waiting_out_the_margin = self.first_replies_wall_ns is not None and not self._margin_passed  # fmt: skip
        return waiting_out_the_margin or self.early_slice_turns > 0

    def _in_margin(self, margin_seconds: float) -> bool:
        """Whether the loop's margin after the first replies is still running. Starts it at the first call, which is
        when every lane has had its first reply."""
        if self.first_replies_wall_ns is None:
            self.first_replies_wall_ns = self._stamp_ns()
            # With no margin there is nothing to wait out.
            self._margin_passed = margin_seconds <= 0
            if not self._margin_passed:
                self.info(
                    f"Loop: measuring starts in {margin_seconds:.0f} s; what is sent until then is not measured"
                )
                asyncio.get_running_loop().call_later(margin_seconds, self._end_margin)
        return not self._margin_passed

    def _end_margin(self) -> None:
        """Start measuring when the margin has passed, whether or not a turn goes out at that moment."""
        self._margin_passed = True
        self._measuring()

    def _measures_for_a_set_time(self) -> bool:
        """Whether the loop's rules set a measuring time for a run of this many users."""
        rules = self.conversation_source.loop_rules
        users = len(self.conversation_source.trajectories)
        return rules.measure_for_seconds is not None and (
            rules.measure_for_from_users is None
            or users >= rules.measure_for_from_users
        )

    def _stop_measuring(self) -> None:
        """End the phase once the loop's measuring time has passed: no new requests go out, and those in flight finish
        and count."""
        if self.lifecycle.is_sending_complete:
            return
        self.measured_window_ns = (self.measuring_started_wall_ns, self._stamp_ns())
        self._end_measuring("time", at_ns=self.measured_window_ns[1])
        self.lanes_measured_to_stop = sorted(self._lanes_in_slice)
        self.info(
            f"Loop: measured for {self.conversation_source.loop_rules.measure_for_seconds:.0f} s; stopping with "
            f"{len(self._lanes_in_slice)} lanes still in their slices; "
            f"{self.early_slice_turns} slice turns were sent before measuring started and not measured"
        )
        self.lifecycle.finish_loop()
        self.credit_issuer.stop_issuing()
        self.credit_issuer.signal_sending_complete()

    def _end_if_not_settled(self) -> None:
        """Stop the run when some lane has still not had a successful first reply at the loop's wait cap."""
        if self.lifecycle.is_sending_complete or not (
            self.first_requests_out or self.lanes_retrying_first_request
        ):
            return
        message = (
            f"Loop: not settled: {len(self.first_requests_out)} first requests still out and "
            f"{len(self.lanes_retrying_first_request)} lanes waiting to retry a failed first request "
            f"{self.conversation_source.loop_rules.measure_wait_cap_seconds:.0f} s into the phase; ending the run "
            f"(raise AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS to wait longer)"
        )
        self.stop_run("first_reply_cap", message)

    def stop_run(self, reason: str, detail: str) -> None:
        """Stop the run before its end: no new requests go out and those in flight are cancelled. The results are
        still written, as an invalid submission that carries the reason. A second stop keeps the first reason."""
        if self.run_stop is not None:
            return
        self.error(detail)
        self.run_stop = RunStop(reason=reason, detail=detail)
        self._end_measuring("stop")
        self.lifecycle.finish_loop()
        # Sending stops before this returns; only the cancelling waits for the event loop.
        self.credit_issuer.stop_issuing()
        self.credit_issuer.signal_sending_complete()
        self._stop_task = asyncio.get_running_loop().create_task(
            self.credit_issuer.cancel_in_flight()
        )
        self._stop_task.add_done_callback(self._note_failed_cancel)

    def _note_failed_cancel(self, cancelling: asyncio.Task) -> None:
        """Log a cancel that failed: the requests it should have cut off then run to their own timeouts."""
        if not cancelling.cancelled() and cancelling.exception() is not None:
            self.error(
                f"Loop: could not cancel the requests in flight after the stop: {cancelling.exception()!r}"
            )

    def _stamp_ns(self) -> int:
        """The time now, in the clock frame the requests' exported times are in, so that the window and the idle
        skips can be set against them. Each stamp is later than the one before: a skip made as measuring ends is
        then never read as inside the window, whatever the clock's step."""
        self._last_stamp_ns = max(self.lifecycle.now_ns(), self._last_stamp_ns + 1)
        return self._last_stamp_ns

    def _end_measuring(self, ended_by: str, at_ns: int | None = None) -> None:
        """Note when measuring ended and why, unless it already has.

        Each ending of the loop's own is noted before it stops the sending. So sending that has already stopped was
        stopped by a limit on the run, at that moment, whatever comes back while requests in flight finish.
        """
        if self.measuring_ended is not None:
            return
        if self.lifecycle.is_sending_complete:
            ended_by, at_ns = "run_limit", self.lifecycle.sending_complete_at_ns
        self.measuring_ended = (at_ns or self._stamp_ns(), ended_by)

    def _stopped_by_run_limit(self, end_ns: int) -> RunStop:
        """The stop to record for a run whose own limit ended it before measuring was whole. Nothing is cancelled
        here: the phase has already stopped sending, and gives requests in flight its grace period."""
        if self.measuring_started_wall_ns is None:
            when = "before measuring started"
        else:
            measured_s = (end_ns - self.measuring_started_wall_ns) / NANOS_PER_SECOND
            when = f"{max(0.0, measured_s):.0f} s into measuring"
        detail = (
            f"Loop: the run reached its own limit (--benchmark-duration, or a request or session count) {when}, "
            f"so its results do not cover the measuring time"
        )
        self.warning(detail)
        return RunStop(reason="run_limit", detail=detail)

    def _end_measuring_at_the_cancel(self) -> None:
        """End measuring because the run was cancelled, unless something ended it sooner.

        As when the measuring time ends it, the rates on each lane's time are then taken over the window, with the
        lanes still in their slices. Left to each lane's whole slice, they would count pauses the run never reached.
        """
        self._end_measuring("cancel")
        end_ns, ended_by = self.measuring_ended
        if ended_by != "cancel" or self.measuring_started_wall_ns is None:
            return
        self.measured_window_ns = (self.measuring_started_wall_ns, end_ns)
        self.lanes_measured_to_stop = sorted(self._lanes_in_slice)

    def loop_slice_times(self, *, cancelled: bool = False) -> LoopSliceTimes | None:
        """Each lane's slice edges and the idle skips, for the throughput time base, and the run's measuring window.

        Called as the phase completes, or with ``cancelled`` as the run is cancelled: measuring that nothing else
        ended, ends here.
        """
        if not self._is_loop or self.config.phase != CreditPhase.PROFILING:
            return None
        source = self.conversation_source
        if cancelled:
            self._end_measuring_at_the_cancel()
        # Only once sending is over. Read any earlier, measuring has not ended, and noting an end here would keep
        # the run from measuring on and mark it as cut short when it later finishes.
        if self.lifecycle.is_sending_complete:
            self._end_measuring("run_limit")
        ended = self.measuring_ended
        if self.run_stop is None and ended is not None and ended[1] == "run_limit":
            self.run_stop = self._stopped_by_run_limit(ended[0])
        window = None
        if self.measuring_started_wall_ns is not None and ended is not None:
            end_ns, ended_by = ended
            window = MeasuringWindow(
                start_ns=self.measuring_started_wall_ns,
                end_ns=max(end_ns, self.measuring_started_wall_ns),
                ended_by=ended_by,
            )
        return LoopSliceTimes(
            edge_ms=[
                source.loop_slice_edge_ms(lane, self._first_measured.get(lane))
                for lane in range(len(source.trajectories))
            ],
            idle_skips=self._idle_skips,
            measured_window_ns=self.measured_window_ns,
            measuring_start_s=None
            if self.measuring_started_at is None
            else self.measuring_started_at - self.phase_started_at,
            window_lanes=self.lanes_measured_to_stop,
            run_stop=self.run_stop,
            loop_run=LoopRun(
                lanes=len(source.trajectories),
                window=window,
                first_replies_ns=self.first_replies_wall_ns,
                idle_skips=self._idle_skips,
                slice_turns=source.loop_slice_turns(),
                slice_turns_before_measuring=[
                    self.early_slice_turns_by_lane[lane]
                    for lane in range(len(source.trajectories))
                ],
            ),
        )

    def _finish_lane_past_its_slice(self, credit: Credit) -> None:
        """Count a returned measured request, and note a lane whose replay has reached past its slice."""
        if credit.slice_lane is not None:
            self.measured_in_flight[credit.slice_lane] = (
                self.measured_in_flight.get(credit.slice_lane, 0) - 1
            )
            self.finish_lane_if_done(credit.slice_lane)
        source = self.conversation_source
        lane = self._lane_of(
            credit.effective_root_correlation_id, credit.x_correlation_id
        )
        timestamp_ms = source.turn_timestamp_ms(
            credit.conversation_id, credit.turn_index
        )
        if (
            lane is not None
            and timestamp_ms is not None
            and source.past_slice(lane, timestamp_ms)
        ):
            self.lanes_scheduled_past.add(lane)
            self.finish_lane_if_done(lane)

    def note_scheduled_turn(self, turn: TurnToSend) -> None:
        """Note a lane whose next scheduled turn is past its slice, before that turn's recorded pause runs out."""
        source = self.conversation_source
        lane = self._lane_of(turn.effective_root_correlation_id, turn.x_correlation_id)
        timestamp_ms = source.turn_timestamp_ms(turn.conversation_id, turn.turn_index)
        if (
            lane is not None
            and timestamp_ms is not None
            and source.past_slice(lane, timestamp_ms)
        ):
            self.lanes_scheduled_past.add(lane)
            self.finish_lane_if_done(lane)

    def finish_lane_if_done(self, lane: int) -> None:
        """Retire a lane once its replay has reached past its slice and none of its measured requests are in flight.

        Ends the phase when the last lane retires, unless the loop measures for a set time: then every lane goes on
        sending, unmeasured, until that time is up, so each run of that size is measured over the same time.
        """
        if (
            lane not in self._lanes_in_slice
            or lane not in self.lanes_scheduled_past
            or self.measured_in_flight.get(lane, 0) > 0
        ):
            return
        self._lanes_in_slice.discard(lane)
        self.info(
            f"Loop: lane {lane} passed its slice, {len(self._lanes_in_slice)} left"
        )
        if not self._lanes_in_slice:
            self.info(
                f"Loop: {self.late_measured_turns} measured turns were sent after their lane passed its slice; "
                f"{self.early_slice_turns} slice turns were sent before measuring started and not measured"
            )
            if (
                self._measures_for_a_set_time()
                and self.measuring_started_at is not None
            ):
                left = (
                    self.measuring_started_at
                    + self.conversation_source.loop_rules.measure_for_seconds
                    - time.monotonic()
                )
                self.info(
                    f"Loop: every lane has passed its slice; sending goes on, unmeasured, for the {left:.0f} s left of "
                    f"the measuring time"
                )
                return
            if self.measuring_started_at is None and self._measures_for_a_set_time():
                self.info(
                    "Loop: every lane has passed its slice before measuring started; sending goes on, and the "
                    "measuring time starts when it would have"
                )
                return
            # A run that measures its slices and sent none of them while measuring has measured nothing: every
            # slice turn went out before measuring started. Ended as any other run it could read as valid.
            if not self._measures_for_a_set_time() and self._measured_no_slice_turn():
                self.stop_run(
                    "nothing_measured",
                    "Loop: every lane finished its slice before measuring started (it starts "
                    f"{self.conversation_source.loop_rules.measure_margin_seconds:.0f} s after the first replies), so "
                    "nothing was measured; ending the run",
                )
                return
            self._end_measuring("slices")
            self.lifecycle.finish_loop()
            self.credit_issuer.signal_sending_complete()

    def note_failed_request(self, credit: Credit, *, cancelled: bool) -> None:
        """Note when a lane's request failed, for the pause before its next one.

        Called before anything is sent on the back of the return: a subagent's last turn can end its session's
        tree, and so start the lane's next session, before the return is observed.
        """
        if not self._is_loop or cancelled or credit.no_request:
            return
        self._last_failure_at = time.monotonic()
        if credit.lane is not None:
            self._lane_failed_at[credit.lane] = self._last_failure_at

    def _warn_at_first_length_refusal(self, error: str | None) -> None:
        """Say once, as it happens, that a request refused as too long has made the run invalid: a user whose
        server's context is set too small would otherwise learn it an hour later, from the verdict."""
        if (
            self._warned_of_length_refusal
            or not self._is_loop
            or self.conversation_source.loop_rules.length_refusal_ends_session
            or not is_context_overflow_response(body=error)
        ):
            return
        self._warned_of_length_refusal = True
        self.warning(
            "Loop: the server refused a request as too long for its context. One refusal makes the run an invalid "
            "submission (length_refusals). The run goes on; stop it to raise the server's context length and start "
            "again."
        )

    def _note_server_outcome(self, failed: bool, error: str | None) -> None:
        """Stop the run once failed requests show the server is dead."""
        # Once measuring has ended, what is still in flight only finishes: a stop then would add nothing but a
        # misleading reason.
        if (
            self._dead_server_watch is None
            or self.run_stop is not None
            or self.measuring_ended is not None
        ):
            return
        # A server that has answered and then refuses a prompt as too long is alive. The refusal is a failed
        # request for the run's checks, and says nothing here.
        refused_for_length = failed and is_context_overflow_response(body=error)
        if refused_for_length and self._server_has_replied:
            return
        self._server_has_replied = self._server_has_replied or not failed
        seen = self._dead_server_watch.observe(failed, time.monotonic())
        if seen is not None:
            # The count cannot tell a dead server from one that refuses every request: the error can.
            # A server's error body can repeat what it was sent: keys and the like are taken out.
            last = f" The last error: {redact_string(error)[:300]}" if error else ""
            self.stop_run("dead_server", f"Loop: {seen}; ending the run.{last}")

    def observe_credit_return(
        self,
        credit: Credit,
        *,
        failed: bool,
        cancelled: bool = False,
        error: str | None = None,
    ) -> None:
        """Track the next live turn for the warmup-to-profile handoff, and each lane's first reply of the phase.
        A failed first request lets the lane's requests through the hold until its next root request is sent.
        Stops the run once failed requests show the server is dead."""
        self._release_turns_that_wait_for(credit, failed=failed and not cancelled)
        # A request the client cut off, or never sent, says nothing about the server.
        if not cancelled and not credit.no_request:
            if failed:
                self._warn_at_first_length_refusal(error)
            self._note_server_outcome(failed, error)
        first_request = (credit.x_correlation_id, credit.turn_index)
        # After a stop, cancelled first requests come back; none is retried.
        # A first request the client cut off did not fail, and is not sent again: the run is over.
        if (
            first_request in self.first_requests_out
            and self.run_stop is None
            and not cancelled
        ):
            self._first_request_back(credit, failed, error)
        # A request that comes back cancelled finishes no slice, after a stop or as the run is cancelled.
        if self._lanes_in_slice and self.run_stop is None and not cancelled:
            self._finish_lane_past_its_slice(credit)
        if not self._accelerated_warmup_started:
            return
        root_correlation_id = credit.effective_root_correlation_id
        lane = self._root_to_lane.get(root_correlation_id)
        if lane is None:
            lane = self._correlation_to_lane.get(credit.x_correlation_id)
        if lane is not None:
            self._root_to_lane[root_correlation_id] = lane
            self._correlation_to_lane[credit.x_correlation_id] = lane
        if credit.is_final_turn:
            self._handoff_credits.pop(credit.x_correlation_id, None)
            self._handoff_returned_at_ns.pop(credit.x_correlation_id, None)
        else:
            self._handoff_credits[credit.x_correlation_id] = credit
            self._handoff_returned_at_ns[credit.x_correlation_id] = (
                time.perf_counter_ns()
            )

    async def _handle_accelerated_warmup_return(self, credit: Credit) -> None:
        """Issue the next compressed turn or recycle a completed tree."""
        if credit.is_final_turn:
            if credit.agent_depth == 0 and not self._has_tree_registry:
                await self._spawn_from_recycle_or_id(
                    credit.conversation_id,
                    finished_correlation_id=credit.x_correlation_id,
                )
            return

        next_meta = self.conversation_source.get_next_turn_metadata(credit)
        turn = TurnToSend.from_previous_credit(credit, next_meta)
        turn = _struct_replace(turn, max_tokens_override=_WARMUP_MAX_TOKENS)
        if turn.agent_depth > 0:
            await self._issue_child_continuation_or_drain(turn)
        else:
            await self.credit_issuer.issue_credit(turn)

    async def _issue_child_continuation_or_drain(self, turn: TurnToSend) -> None:
        """Dispatch a DAG child continuation, draining the join on refusal.

        ``dispatch_child_turn`` returns True iff the turn reached the wire; on
        any refusal (e.g. the ``--request-count`` cap) notify the orchestrator
        so the parent's join drains deterministically instead of deadlocking on
        a child whose remaining turns will never be issued.
        """
        on_wire = await self.credit_issuer.dispatch_child_turn(turn)
        if not on_wire and self.branch_orchestrator is not None:
            await self.branch_orchestrator.on_child_stopped(turn.x_correlation_id)

    async def finalize_phase(self) -> None:
        """Persist the drained accelerated-warmup DAG for profiling."""
        if self._lanes_in_slice:
            total = len(self.conversation_source.trajectories)
            self.warning(
                f"Loop: stopped with {len(self._lanes_in_slice)} of {total} slices "
                "unfinished, so these results do not cover the whole loop."
            )
        if self._system_idle_gap_cap_seconds is not None:
            self.scheduler.set_drain_observer(None)
            self.info(
                "Global system-idle cap summary: "
                f"limit={self._system_idle_gap_cap_seconds:g}s, "
                f"jumps={self._system_idle_jump_count}, "
                f"skipped={self._system_idle_seconds_skipped:.3f}s"
            )
        if not self._accelerated_warmup_started:
            return
        finalized_at_ns = time.perf_counter_ns()
        states_by_lane = self._build_handoff_states(finalized_at_ns=finalized_at_ns)
        boundaries_by_lane = {
            lane: self._build_handoff_replay_boundaries(states)
            for lane, states in states_by_lane.items()
        }
        self.conversation_source.trajectories = self._build_handoff_trajectories(
            states_by_lane, boundaries_by_lane
        )
        self.info(
            "WARMUP cache pressure handoff: persisted "
            f"{sum(len(states) for states in states_by_lane.values())} live streams"
        )

    def _build_handoff_states(
        self, *, finalized_at_ns: int | None = None
    ) -> dict[int, list[ConversationState]]:
        """Convert drained credits and join annotations into lane states."""
        if finalized_at_ns is None:
            finalized_at_ns = time.perf_counter_ns()
        blocked, child_annotations = self._handoff_annotations()
        states_by_lane: dict[int, list[ConversationState]] = {
            lane: [] for lane in range(len(self.conversation_source.trajectories))
        }
        seen_states = self._add_returned_handoff_states(
            states_by_lane,
            blocked=blocked,
            child_annotations=child_annotations,
            finalized_at_ns=finalized_at_ns,
        )
        self._add_pending_handoff_states(
            states_by_lane, seen_states, child_annotations=child_annotations
        )
        return states_by_lane

    def _handoff_annotations(
        self,
    ) -> tuple[dict[str, int], dict[str, list[tuple[str | None, int | None]]]]:
        if self.branch_orchestrator is None:
            return {}, {}
        return self.branch_orchestrator.snapshot_annotations()

    @staticmethod
    def _child_join_from_annotations(
        child_annotations: dict[str, list[tuple[str | None, int | None]]],
        correlation_id: str,
    ) -> tuple[str | None, int | None, tuple[tuple[str, int], ...]]:
        """Unpack primary join fields plus full multi-gate memberships."""
        memberships = [
            (branch_id, gated_idx)
            for branch_id, gated_idx in child_annotations.get(correlation_id, [])
            if branch_id is not None and gated_idx is not None
        ]
        if not memberships:
            return None, None, ()
        branch_id, join_target = memberships[0]
        return branch_id, join_target, tuple(memberships)

    def _add_returned_handoff_states(
        self,
        states_by_lane: dict[int, list[ConversationState]],
        *,
        blocked: dict[str, int],
        child_annotations: dict[str, list[tuple[str | None, int | None]]],
        finalized_at_ns: int,
    ) -> set[tuple[str, str, int]]:
        seen_states: set[tuple[str, str, int]] = set()
        for credit in self._handoff_credits.values():
            handoff = self._returned_credit_handoff_state(
                credit,
                blocked=blocked,
                child_annotations=child_annotations,
                finalized_at_ns=finalized_at_ns,
            )
            if handoff is None:
                continue
            lane, state = handoff
            seen_states.add(
                (state.conversation_id, state.x_correlation_id, state.next_turn_index)
            )
            states_by_lane[lane].append(state)
        return seen_states

    def _returned_credit_handoff_state(
        self,
        credit: Credit,
        *,
        blocked: dict[str, int],
        child_annotations: dict[str, list[tuple[str | None, int | None]]],
        finalized_at_ns: int,
    ) -> tuple[int, ConversationState] | None:
        lane = self._root_to_lane.get(credit.effective_root_correlation_id)
        if lane is None or credit.turn_index + 1 >= credit.num_turns:
            return None
        branch_id, join_target, memberships = self._child_join_from_annotations(
            child_annotations, credit.x_correlation_id
        )
        return lane, ConversationState(
            conversation_id=credit.conversation_id,
            x_correlation_id=credit.x_correlation_id,
            next_turn_index=credit.turn_index + 1,
            next_dispatch_offset_ms=self._handoff_residual_delay_ms(
                credit, finalized_at_ns=finalized_at_ns
            ),
            agent_depth=credit.agent_depth,
            parent_correlation_id=credit.parent_correlation_id,
            root_correlation_id=credit.root_correlation_id,
            waiting_on_children=credit.x_correlation_id in blocked,
            join_target_turn_index=blocked.get(credit.x_correlation_id, join_target),
            branch_id=branch_id,
            join_gate_memberships=memberships,
            branch_mode=credit.branch_mode,
        )

    def _add_pending_handoff_states(
        self,
        states_by_lane: dict[int, list[ConversationState]],
        seen_states: set[tuple[str, str, int]],
        *,
        child_annotations: dict[str, list[tuple[str | None, int | None]]],
    ) -> None:
        for root_correlation_id, turns in self._pending_handoff_turns_by_root().items():
            for turn in turns:
                handoff = self._pending_turn_handoff_state(
                    root_correlation_id,
                    turn,
                    seen_states,
                    child_annotations=child_annotations,
                )
                if handoff is None:
                    continue
                lane, state_key, state = handoff
                seen_states.add(state_key)
                states_by_lane[lane].append(state)

    def _pending_handoff_turns_by_root(self) -> dict[str, tuple[TurnToSend, ...]]:
        pending_by_root_getter = getattr(
            self.credit_issuer.replay_gate, "pending_turns_by_root", None
        )
        if callable(pending_by_root_getter):
            pending_by_root = dict(pending_by_root_getter())
        else:
            pending_by_root = {}
        pending_turns_getter = getattr(
            self.credit_issuer.replay_gate, "pending_turns", None
        )
        if callable(pending_turns_getter):
            for root_correlation_id in self._root_to_lane:
                pending_by_root.setdefault(
                    root_correlation_id,
                    tuple(pending_turns_getter(root_correlation_id)),
                )
        return pending_by_root

    def _pending_turn_handoff_state(
        self,
        root_correlation_id: str,
        turn: TurnToSend,
        seen_states: set[tuple[str, str, int]],
        *,
        child_annotations: dict[str, list[tuple[str | None, int | None]]],
    ) -> tuple[int, tuple[str, str, int], ConversationState] | None:
        lane = self._handoff_lane_for_turn(root_correlation_id, turn)
        state_key = (turn.conversation_id, turn.x_correlation_id, turn.turn_index)
        if (
            lane is None
            or state_key in seen_states
            or turn.turn_index >= turn.num_turns
        ):
            return None
        self._root_to_lane[turn.effective_root_correlation_id] = lane
        branch_id, join_target, memberships = self._child_join_from_annotations(
            child_annotations, turn.x_correlation_id
        )
        state = ConversationState(
            conversation_id=turn.conversation_id,
            x_correlation_id=turn.x_correlation_id,
            next_turn_index=turn.turn_index,
            next_dispatch_offset_ms=0.0,
            agent_depth=turn.agent_depth,
            parent_correlation_id=turn.parent_correlation_id,
            root_correlation_id=turn.root_correlation_id,
            waiting_on_children=False,
            join_target_turn_index=join_target,
            branch_id=branch_id,
            join_gate_memberships=memberships,
            branch_mode=turn.branch_mode,
        )
        return lane, state_key, state

    def _handoff_lane_for_turn(
        self, root_correlation_id: str, turn: TurnToSend
    ) -> int | None:
        lane = self._root_to_lane.get(root_correlation_id)
        if lane is not None:
            return lane
        lane = self._root_to_lane.get(turn.effective_root_correlation_id)
        if lane is not None:
            return lane
        if turn.parent_correlation_id is not None:
            lane = self._correlation_to_lane.get(turn.parent_correlation_id)
            if lane is not None:
                return lane
        return self._correlation_to_lane.get(turn.x_correlation_id)

    def _handoff_residual_delay_ms(
        self, credit: Credit, *, finalized_at_ns: int
    ) -> float:
        """Delay before a warmup-handoff stream should issue in PROFILING.

        Accelerated warmup intentionally removes idle gaps while it is building
        KV pressure. At the profiling boundary, however, firing every drained
        stream at once creates an artificial burst. Preserve the local replay
        cadence by carrying the next turn's recorded delay forward, minus any
        wall-clock time already spent waiting for the warmup drain/finalize.
        """
        delay_ms = self._handoff_base_delay_ms(credit)
        returned_at_ns = self._handoff_returned_at_ns.get(credit.x_correlation_id)
        if returned_at_ns is not None:
            elapsed_ms = max(0.0, (finalized_at_ns - returned_at_ns) / 1_000_000.0)
            delay_ms = max(0.0, delay_ms - elapsed_ms)
        if self._phase_offset_cap_ms is not None:
            delay_ms = min(delay_ms, self._phase_offset_cap_ms)
        return delay_ms

    def _handoff_base_delay_ms(self, credit: Credit) -> float:
        """Recorded delay from a returned warmup credit to its next turn."""
        try:
            next_meta = self.conversation_source.get_next_turn_metadata(credit)
        except (KeyError, ValueError):
            return 0.0

        delay_ms = _as_timestamp_ms(getattr(next_meta, "delay_ms", None))
        if delay_ms is not None:
            return max(0.0, delay_ms)

        try:
            metadata = self.conversation_source.get_metadata(credit.conversation_id)
        except KeyError:
            return 0.0
        if credit.turn_index < 0 or credit.turn_index + 1 >= len(metadata.turns):
            return 0.0

        previous_meta = metadata.turns[credit.turn_index]
        previous_ts_ms = _as_timestamp_ms(getattr(previous_meta, "timestamp_ms", None))
        next_ts_ms = _as_timestamp_ms(
            getattr(metadata.turns[credit.turn_index + 1], "timestamp_ms", None)
        )
        if previous_ts_ms is None or next_ts_ms is None:
            return 0.0

        previous_api_ms = _as_timestamp_ms(getattr(previous_meta, "api_time_ms", None))
        previous_duration_ms = max(0.0, previous_api_ms or 0.0)
        return max(0.0, next_ts_ms - previous_ts_ms - previous_duration_ms)

    def _build_handoff_replay_boundaries(
        self, states: list[ConversationState]
    ) -> tuple[ReplayResumeBoundary, ...]:
        """Merge live stream positions with terminal history from warmup."""
        next_turn_by_conversation = {
            state.conversation_id: state.next_turn_index
            for state in states
            if state.next_turn_index > 0
        }
        if states:
            root_correlation_id = self._lane_root_corr(
                TrajectorySnapshot(t_star_ms=0.0, states=tuple(states))
            )
            if root_correlation_id is not None:
                for boundary in self.credit_issuer.replay_gate.completed_prefixes(
                    root_correlation_id
                ):
                    next_turn_by_conversation[boundary.conversation_id] = max(
                        next_turn_by_conversation.get(boundary.conversation_id, 0),
                        boundary.next_turn_index,
                    )
        return tuple(
            ReplayResumeBoundary(conversation_id, next_turn_index)
            for conversation_id, next_turn_index in sorted(
                next_turn_by_conversation.items()
            )
        )

    def _build_handoff_trajectories(
        self,
        states_by_lane: dict[int, list[ConversationState]],
        boundaries_by_lane: dict[int, tuple[ReplayResumeBoundary, ...]],
    ) -> list[Trajectory]:
        """Build the shared trajectory list consumed by profiling."""
        rebuilt: list[Trajectory] = []
        for lane, previous in enumerate(self.conversation_source.trajectories):
            states = states_by_lane[lane]
            boundaries = boundaries_by_lane[lane]
            if not states:
                trace_id = self.conversation_source.next_recycle_conversation_id()
                if trace_id is None:
                    rebuilt.append(previous)
                    continue
                correlation_id = str(uuid.uuid4())
                states = [
                    ConversationState(
                        conversation_id=trace_id,
                        x_correlation_id=correlation_id,
                        next_turn_index=0,
                    )
                ]
                boundaries = ()
            root_state = next(
                (state for state in states if state.agent_depth == 0), None
            )
            root_trace_id = (
                root_state.conversation_id
                if root_state is not None
                else previous.conversation_id
            )
            rebuilt.append(
                Trajectory(
                    conversation_id=root_trace_id,
                    start_turn_index=(
                        root_state.next_turn_index if root_state is not None else 0
                    ),
                    snapshot=TrajectorySnapshot(
                        t_star_ms=0.0,
                        states=tuple(
                            sorted(
                                states,
                                key=lambda state: (
                                    state.agent_depth,
                                    state.x_correlation_id,
                                ),
                            )
                        ),
                        replay_resume_boundaries=boundaries,
                    ),
                    x_correlation_id=(
                        root_state.x_correlation_id
                        if root_state is not None
                        else previous.x_correlation_id
                    ),
                )
            )
        return rebuilt

    async def _execute_profiling(self) -> None:
        """Resume each trajectory at ``k_i + 1`` to seed the steady state.

        All trajectories are dispatched concurrently so the full concurrency
        target is reached as fast as slot limits allow, rather than
        serializing over N credit round-trips. Subsequent turns and
        recycle-pool sessions are dispatched from handle_credit_return.
        """
        spread_s = self._profiling_spread_seconds()
        mode = "burst" if self._burst_phase_starts else "spread"
        self.info(
            f"PROFILING execute: resuming {len(self.conversation_source.trajectories)} "
            f"trajectory sessions ({mode}; first-request spread {spread_s:.1f}s)"
        )
        # return_exceptions=True keeps ownership of every lane until it
        # settles: a bare gather would re-raise the first failure while the
        # sibling coroutines keep issuing credits into a failing phase,
        # unreachable by the phase runner's cancellation.
        results = await asyncio.gather(
            *(
                self._dispatch_one_profiling_trajectory(trajectory, lane)
                for lane, trajectory in enumerate(self.conversation_source.trajectories)
            ),
            return_exceptions=True,
        )
        if self.dispatching_first_requests:
            self.dispatching_first_requests = False
            self._release_if_first_requests_back()
        first_error: BaseException | None = None
        for lane, result in enumerate(results):
            if not isinstance(result, BaseException):
                continue
            trace_id = self.conversation_source.trajectories[lane].conversation_id
            self.error(
                f"PROFILING dispatch failed for lane {lane} "
                f"(trace_id={trace_id!r}): {result!r}"
            )
            if first_error is None:
                first_error = result
        if first_error is not None:
            raise first_error

    def _profiling_spread_seconds(self) -> float:
        """Window over which each trajectory's FIRST request fires, in seconds.

        Per trajectory the first request is its earliest dispatchable stream
        (``min`` of the lane offsets after the leading-idle shift; t0=0 spread,
        or t0=lane-min burst). This returns max-minus-min of those per-trajectory
        first-request offsets -- the ramp-in window. Later streams in a
        trajectory (subagents that spawn further out at their own faithful
        offsets) are excluded: including them would report the full per-
        trajectory replay span, not how long the trajectories take to start.
        Logged once at phase start; 0.0 when there is nothing to spread.
        """
        first_offsets: list[float] = []
        for trajectory in self.conversation_source.trajectories:
            if trajectory.snapshot is None:
                continue
            dispatchable = [
                s for s in trajectory.snapshot.states if not s.waiting_on_children
            ]
            if not dispatchable:
                continue
            leading_shift_ms = self._leading_idle_shift_ms(
                s.next_dispatch_offset_ms for s in dispatchable
            )
            lane_offsets = [
                s.next_dispatch_offset_ms - leading_shift_ms for s in dispatchable
            ]
            lane_t0 = min(lane_offsets) if self._burst_phase_starts else 0.0
            first_offsets.append(min(lane_offsets) - lane_t0)
        if not first_offsets:
            return 0.0
        return (max(first_offsets) - min(first_offsets)) / MILLIS_PER_SECOND

    async def _dispatch_one_profiling_trajectory(
        self, trajectory: Trajectory, lane: int
    ) -> None:
        """Dispatch one lane's initial PROFILING credit (run under gather)."""
        if trajectory.snapshot is not None:
            await self._dispatch_snapshot_for_profiling(trajectory, lane)
            return

        session = self.conversation_source.session_for(trajectory)
        self._correlation_to_lane[session.x_correlation_id] = lane
        self._mint_marker_for_session(
            session.effective_root_correlation_id, trajectory.conversation_id, lane
        )
        resume_index = trajectory.start_turn_index + 1
        num_turns = len(session.metadata.turns)

        if resume_index >= num_turns:
            # Trajectory's k_i was already the last turn (rare: happens
            # only for very short traces). Skip directly to recycle.
            self.debug(
                lambda: (
                    f"Trajectory {trajectory.conversation_id} "
                    f"k_i={trajectory.start_turn_index} >= last turn "
                    f"(n={num_turns}); recycling immediately"
                )
            )
            await self._spawn_from_recycle_or_id(
                trajectory.conversation_id,
                finished_correlation_id=session.x_correlation_id,
            )
            return

        turn = self._build_turn_for_session(session, resume_index)
        await self.credit_issuer.issue_credit(turn)

    async def handle_credit_return(
        self, credit: Credit, *, error: str | None = None
    ) -> None:
        """Dispatch next turn or recycle on session completion.

        WARMUP returns are no-ops at the strategy level; phase termination is
        handled by ``SendingCompleteStopCondition`` + grace period. Terminal
        WARMUP failures are routed by ``CreditCallbackHandler`` directly into
        ``record_warmup_failure`` and surfaced at WARMUP teardown.

        PROFILING: if not the final turn, dispatch the next turn honoring
        trace ``delay_ms``. If the final turn just completed, recycle the
        trace_id and spawn a fresh session from the next queued trace_id.

        Context-overflow short-circuit: when a non-final turn returns with an
        error body matching the AgentX context-overflow allowlist, recycle the
        trajectory immediately instead of dispatching subsequent turns. Once a
        trajectory has blown past the model's context limit, every later turn's
        cumulative prompt will too — continuing to dispatch them just wastes
        compute and inflates the run's overflow rate. This mirrors the
        kv-cache-tester behavior of marking the user "truncated" on the first
        context-length error and removing them from the active pool.

        A loop whose rules say a length refusal does not end the session takes
        no short-circuit: the refused turn is a failed request like any other,
        and every later turn is sent, so a server that cannot hold the long
        prompts fails them and does not skip them.

        DAG-child final turns short-circuit: child terminal completion is
        owned by ``BranchOrchestrator`` (the callback handler invokes
        ``on_child_leaf_reached`` / ``on_child_errored`` before the strategy).
        The strategy must not push child conversation_ids into the recycle
        pool — they're not root pool entries, and they repeat across recycle
        passes of the parent, which would trip the double-recycle guard the
        second time the parent re-runs.
        """
        if self.config.phase == CreditPhase.WARMUP:
            await self._handle_warmup_return(credit)
            return

        terminal_overflow = (
            credit.length_refusal_ends_session
            and not credit.is_final_turn
            and error is not None
            and is_context_overflow_response(body=error)
        )

        if credit.agent_depth > 0:
            if not credit.is_final_turn and not terminal_overflow:
                await self._dispatch_next_turn(credit)
                return
            if terminal_overflow and self.branch_orchestrator is not None:
                await self.branch_orchestrator.on_child_stopped(credit.x_correlation_id)
            self._session_marker.pop(credit.x_correlation_id, None)
            lane = self._correlation_to_lane.pop(credit.x_correlation_id, None)
            # Under the registry the orchestrator's descendant-done hook drives
            # tree drain + lane recycle (see _on_tree_drained); the legacy path
            # tracks rootless drain here instead.
            if (
                not self._has_tree_registry
                and lane is not None
                and lane in self._rootless_lane_outstanding
            ):
                await self._on_rootless_child_done(lane)
            return

        if not credit.is_final_turn and not terminal_overflow:
            await self._dispatch_next_turn(credit)
            return

        if terminal_overflow:
            self.info(
                lambda: (
                    f"Terminating trajectory {credit.conversation_id} early at "
                    f"turn {credit.turn_index}/{credit.num_turns - 1}: "
                    f"context-overflow error from server"
                )
            )

        # Under the registry, the root's slot is held until its WHOLE tree
        # drains: the callback handler already called registry.on_root_terminal
        # (after intercept), and recycle of the freed lane is driven by the
        # registry drain callback (_on_tree_drained) once every descendant has
        # also finished. Recycling here would start a fresh root while this
        # tree's background subagents are still running -> concurrency overshoot.
        if self._has_tree_registry:
            return

        await self._spawn_from_recycle_or_id(
            credit.conversation_id,
            finished_correlation_id=credit.x_correlation_id,
        )

    async def _handle_warmup_return(self, credit: Credit) -> None:
        """Advance baseline warmup into the optional cache-pressure stage."""
        if self._cache_warmup_duration is None:
            return
        if self._accelerated_warmup_started:
            await self._handle_accelerated_warmup_return(credit)
            return
        self._baseline_warmup_returns[credit.x_correlation_id] = credit
        if (
            len(self._baseline_warmup_returns)
            >= self.conversation_source.warmup_credit_count
        ):
            await self._start_accelerated_warmup()

    async def _dispatch_next_turn(self, credit: Credit) -> None:
        """Issue the next turn of an in-progress session, honoring delay_ms.

        DAG child continuations (``agent_depth > 0``) go through the single
        child-issuance chokepoint (``_issue_child_continuation_or_drain``) so a
        ``--request-count`` cap refusal is routed to ``on_child_stopped`` (drain
        the parent join) instead of being silently swallowed by the discarded
        ``issue_credit`` return -- including on the delayed (``delay_ms``) path,
        where the refusal would otherwise fire long after the callback handler
        decided the child could proceed. Root continuations keep ``issue_credit``.
        """
        next_meta = self.conversation_source.get_next_turn_metadata(credit)
        turn = TurnToSend.from_previous_credit(credit, next_meta)
        if self._lanes_in_slice:
            self.note_scheduled_turn(turn)

        coro = (
            self._issue_child_continuation_or_drain(turn)
            if turn.agent_depth > 0
            else self.credit_issuer.issue_credit(turn)
        )
        delay_ms = next_meta.delay_ms or 0
        if self._lane_failed_at:
            # A lane whose request failed does not send its next one at once: see LoopRules.
            lane = self._lane_of(
                turn.effective_root_correlation_id, turn.x_correlation_id
            )
            if lane is not None:
                delay_ms = max(delay_ms, self._pause_left(lane) * MILLIS_PER_SECOND)
        if delay_ms > 0:
            self.scheduler.schedule_later(delay_ms / MILLIS_PER_SECOND, coro)
        else:
            await coro

    async def _spawn_from_recycle_or_id(
        self,
        finished_trace_id: str,
        *,
        finished_correlation_id: str,
    ) -> None:
        """Recycle a finished root: release its lane and start a fresh session.

        The next root is drawn from the dataset sampler (see
        ``_dispatch_recycled_on_lane``), so the just-finished trace_id no longer
        needs re-enqueuing -- the sampler will hand it back in its own rotation.
        Skipped when the phase has entered cooldown (in-flight returns must not
        start new sessions); the double-recycle guard still fires so a duplicate
        final-turn return can't spawn twice.
        """
        # Double-recycle guard. Raise rather than gate on __debug__ — `python -O`
        # would otherwise let the duplicate-final-turn corruption escape silently.
        if finished_correlation_id in self._in_flight_recycled:
            raise RuntimeError(
                f"Double recycle of correlation_id {finished_correlation_id!r} "
                f"(trace_id={finished_trace_id!r}) - handle_credit_return "
                "invoked twice for the same final turn"
            )
        self._in_flight_recycled.add(finished_correlation_id)
        # Bound the guard set: evict the oldest retained correlation_ids once the
        # window is full so a long, high-throughput run does not accumulate one
        # entry per recycled session forever.
        self._recycle_guard_order.append(finished_correlation_id)
        while len(self._recycle_guard_order) > self._recycle_guard_max_window:
            self._in_flight_recycled.discard(self._recycle_guard_order.popleft())

        # Prune so every early-return path leaves dicts clean.
        self._session_marker.pop(finished_correlation_id, None)
        self._root_to_lane.pop(finished_correlation_id, None)
        lane = self._release_lane_for(finished_correlation_id, finished_trace_id)
        await self._dispatch_recycled_on_lane(lane)

    async def _dispatch_recycled_on_lane(self, lane: int) -> None:
        """Draw the next root from the dataset sampler and dispatch its turn-0
        session onto ``lane``.

        Shared by ``_spawn_from_recycle_or_id`` (a finished root recycling) and
        ``_on_rootless_child_done`` (a drained rootless lane recycling into its
        first real root). The recycled session restarts at turn 0 with a fresh
        x_correlation_id and a freshly minted cache-bust marker (nothing
        warmed). No-op during cooldown -- in-flight returns must not start new
        sessions -- or when the sampler yields no spawnable root.
        """
        if not self.stop_checker.can_start_new_session():
            return

        next_trace_id = (
            self.conversation_source.next_loop_root(lane)
            if self._is_loop
            else self.conversation_source.next_recycle_conversation_id()
        )
        if next_trace_id is None:
            return

        session = self._build_session_for_trace(next_trace_id)
        if session is None or not session.metadata.turns:
            return

        self._correlation_to_lane[session.x_correlation_id] = lane
        self._root_to_lane[session.effective_root_correlation_id] = lane
        self._mint_marker_for_session(
            session.effective_root_correlation_id, next_trace_id, lane
        )

        turn = self._build_turn_for_session(session, 0)
        await self.credit_issuer.issue_credit(turn)

    async def _on_rootless_child_done(self, lane: int) -> None:
        """Account a rootless lane's background child completing.

        Until the last background child drains, the lane keeps its lane credit
        (it is still doing background work). When the final one finishes,
        release the credit and recycle the lane into a fresh turn-0 root so it
        keeps contributing load for the rest of the phase instead of going dark
        (the leak this whole path fixes). The fresh root acquires its own
        session slot via ``issue_credit``; releasing the lane credit first keeps
        the slot budget balanced.
        """
        remaining = self._rootless_lane_outstanding.get(lane, 0) - 1
        if remaining > 0:
            self._rootless_lane_outstanding[lane] = remaining
            return

        self._rootless_lane_outstanding.pop(lane, None)
        self.credit_issuer.release_lane_credit()
        await self._dispatch_recycled_on_lane(lane)

    async def _dispatch_snapshot_for_profiling(
        self, trajectory: Trajectory, lane: int
    ) -> None:
        """Resume one trajectory's streams for PROFILING.

        Each stream profiles from turn ``next_turn_index`` (the first turn at
        or after t*; its predecessor, if any, was primed during WARMUP).

        Dispatch anchoring depends on ``--burst-phase-starts``: by default
        (spread) ``t0_offset = 0`` so each stream waits out its recorded offset
        from t* -- the leading t*->first-request gap is preserved and lanes
        ramp in. With ``--burst-phase-starts`` the trajectory's earliest
        post-t* request is anchored at profiling-time 0 (subtracting T0, the
        min offset) so the lane bursts at once. Relative timing among the
        trajectory's streams and turns is identical either way -- only the
        per-lane start offset differs.

        Gated parents (``waiting_on_children``) are not dispatched here; their
        join is seeded with the orchestrator and their gated turn fires when
        the blocking children complete during PROFILING. No stream completes
        during WARMUP (warmup only ever sends a non-terminal turn), so there
        is no warmup-continuation or terminal-root recycle step.
        """
        snapshot = self._get_snapshot(trajectory)
        for state in snapshot.states:
            self._correlation_to_lane[state.x_correlation_id] = lane
            self._root_to_lane[state.root_correlation_id or state.x_correlation_id] = (
                lane
            )
            self._mint_marker_for_session(
                state.root_correlation_id or state.x_correlation_id,
                state.conversation_id,
                lane,
            )

        if self.branch_orchestrator is not None:
            self.branch_orchestrator.seed_snapshot(
                snapshot.states,
                cache_bust_markers=self._session_marker,
            )

        dispatchable = [s for s in snapshot.states if not s.waiting_on_children]
        # A lane needs its own session credit when it dispatches no
        # slot-acquiring depth-0 root credit at PROFILING start. Two cases:
        #   - rootless: the root's turns are all before t*, so the snapshot has
        #     no root state at all -- only its background ::fa:/::aux: subagents.
        #   - gated parent: a root state exists but waits on a child join, so it
        #     is excluded from ``dispatchable`` and resumes only when its
        #     children complete.
        # Without a lane credit such a lane holds no session slot: rootless
        # silently drops below --concurrency, and a gated parent over-releases
        # the limiter when its join's final turn later fires. Acquire one slot
        # for the LANE itself; its subagents/sidecars still acquire none.
        has_dispatchable_root = any(
            s.conversation_id == trajectory.conversation_id
            and not s.waiting_on_children
            for s in snapshot.states
        )
        has_root_state = any(
            s.conversation_id == trajectory.conversation_id for s in snapshot.states
        )
        if not has_dispatchable_root and dispatchable:
            lane_root_corr = self._lane_root_corr(snapshot)
            # The lane credit IS this tree's session slot. root_pending=True for
            # a gated parent (its root credit will still run the join turn and
            # reach a terminal turn); False for a truly rootless lane (no root
            # credit ever -- it drains on its background subagents alone). Under
            # the registry the slot is released and the lane recycled when the
            # tree drains; the legacy path uses _rootless_lane_outstanding.
            if self._has_tree_registry and lane_root_corr is not None:
                self._correlation_to_lane[lane_root_corr] = lane
            # A gated parent's turn 0 was before t*, so it never dispatches a
            # session-start root credit -- yet its join turn reaches a terminal
            # turn that bumps completed_sessions. Pass its remaining turn count
            # (num_turns - gated_turn_index) so acquire_lane_credit counts it in
            # sent_sessions / total_session_turns and in_flight_sessions stays
            # non-negative. Rootless lanes (no root state) reach no terminal turn.
            gated_session_turns = 0
            if has_root_state:
                gated_state = next(
                    (
                        s
                        for s in snapshot.states
                        if s.conversation_id == trajectory.conversation_id
                        and s.waiting_on_children
                    ),
                    None,
                )
                if gated_state is not None:
                    gated_session = self.conversation_source.session_for_state(
                        gated_state
                    )
                    gated_session_turns = max(
                        0,
                        len(gated_session.metadata.turns) - gated_state.next_turn_index,
                    )
            await self.credit_issuer.acquire_lane_credit(
                lane_root_corr,
                root_pending=has_root_state,
                session_turns=gated_session_turns,
            )
            if not self._has_tree_registry and not has_root_state:
                self._rootless_lane_outstanding[lane] = len(dispatchable)
        # Cap the leading idle (t* -> the trajectory's earliest post-t* request)
        # by shifting EVERY stream left by the same excess, so an idle-at-t*
        # trajectory ramps in within the cap instead of going dead for the whole
        # run -- while preserving the recorded spacing among streams. A per-stream
        # min(offset, cap) clamp would instead collapse every idle subagent onto
        # t=cap. The idle-gap warp already bounded inter-request gaps at load
        # time; this fixes the one gap it cannot see (t* is not a request).
        # Spread (default): t0 = 0, each lane fires at its (shifted) offset from
        # t*. Burst (--burst-phase-starts): t0 = the lane's min offset, anchoring
        # the earliest post-t* request at profiling-0.
        leading_shift_ms = self._leading_idle_shift_ms(
            s.next_dispatch_offset_ms for s in dispatchable
        )
        offset_by_corr = {
            s.x_correlation_id: s.next_dispatch_offset_ms - leading_shift_ms
            for s in dispatchable
        }
        if self._burst_phase_starts and offset_by_corr:
            t0_offset_ms = min(offset_by_corr.values())
        else:
            t0_offset_ms = 0.0
        for state in dispatchable:
            session = self.conversation_source.session_for_state(state)
            turn = self._build_turn_for_session(session, state.next_turn_index)
            if state.agent_depth == 0:
                turn = _struct_replace(turn, is_session_start=True)
            delay_s = (
                offset_by_corr[state.x_correlation_id] - t0_offset_ms
            ) / MILLIS_PER_SECOND
            if self._is_loop and not self.credit_issuer.replay_gate.is_ready(turn):
                # It goes out when the request it waits for has ended, not when the recording sent it.
                delay_s = 0.0
            if delay_s > 0:
                self.scheduler.schedule_later(
                    delay_s,
                    self.credit_issuer.issue_credit(turn),
                )
            else:
                await self.credit_issuer.issue_credit(turn)

    def _get_snapshot(self, trajectory: Trajectory) -> TrajectorySnapshot:
        """Return the persistent sampled snapshot for a trajectory lane.

        ``TrajectorySource`` constructs each timestamped lane once and is
        shared across WARMUP and PROFILING. Reusing that realized graph keeps
        every continuing root and subagent on the same ``X-Session-ID`` across
        the phase boundary.
        """
        assert trajectory.snapshot is not None
        return trajectory.snapshot

    def _release_lane_for(
        self, finished_correlation_id: str, finished_trace_id: str
    ) -> int:
        """Pop and return the lane for a finished correlation_id.

        Missing entry means upstream bookkeeping was violated; log loudly and
        fall back to lane 0 so recycle still progresses. Silent skip would
        wedge the queue head.
        """
        if finished_correlation_id not in self._correlation_to_lane:
            self.warning(
                lambda: (
                    f"Recycle: finished_correlation_id={finished_correlation_id!r} "
                    f"missing from _correlation_to_lane; bookkeeping invariant "
                    f"violated. Falling back to lane 0 for trace_id={finished_trace_id!r}."
                )
            )
            return 0
        return self._correlation_to_lane.pop(finished_correlation_id)

    def _lane_credit_lane_counts(self) -> tuple[int, int]:
        """Count PROFILING lanes that dispatch no root credit at start and so
        hold a lane credit: ``(rootless, gated_parent)``.

        Rootless = the snapshot has no root state (the root's turns are all
        before t*); gated = a root state exists but waits on a child join. Only
        lanes with at least one dispatchable stream are counted (an empty lane
        dispatches nothing and takes no credit). Mirrors the dispatch-time
        condition in ``_dispatch_snapshot_for_profiling``; used for the setup
        log so an under-target run is diagnosable.
        """
        rootless = gated = 0
        for trajectory in self.conversation_source.trajectories:
            snapshot = trajectory.snapshot
            if snapshot is None:
                continue
            states = snapshot.states
            if not any(not s.waiting_on_children for s in states):
                continue
            if any(
                s.conversation_id == trajectory.conversation_id
                and not s.waiting_on_children
                for s in states
            ):
                continue
            if any(s.conversation_id == trajectory.conversation_id for s in states):
                gated += 1
            else:
                rootless += 1
        return rootless, gated

    def _build_session_for_trace(self, trace_id: str) -> SampledSession | None:
        """Build a fresh SampledSession for a recycled trace_id starting at turn 0."""
        metadata_lookup = self.conversation_source._metadata_lookup
        meta = metadata_lookup.get(trace_id)
        if meta is None:
            self.warning(
                f"Recycled trace_id {trace_id!r} missing from metadata lookup; "
                "skipping spawn"
            )
            return None
        return SampledSession(
            conversation_id=trace_id,
            metadata=meta,
            x_correlation_id=str(uuid.uuid4()),
            start_turn_index=0,
        )

    def _build_turn_for_session(
        self, session: SampledSession, turn_index: int
    ) -> TurnToSend:
        """Build a TurnToSend for the given session at the given turn index."""
        base = session.build_turn_at_index(turn_index)
        marker = self._session_marker.get(session.effective_root_correlation_id)
        updates: dict[str, object] = {}
        if self.config.phase == CreditPhase.WARMUP:
            updates["max_tokens_override"] = _WARMUP_MAX_TOKENS
        if marker is not None or self._cache_bust_target != CacheBustTarget.NONE:
            updates["cache_bust_marker"] = marker
            updates["cache_bust_target"] = self._cache_bust_target
        if not updates:
            return base
        return _struct_replace(base, **updates)

    def _mint_marker_for_session(
        self, root_correlation_id: str, conversation_id: str, trajectory_index: int
    ) -> str | None:
        """Mint (or reuse) the cache-bust marker for a session's trajectory TREE.

        Keyed by ``root_correlation_id`` (not the session's own id), so the
        depth-0 root and every descendant (subagents, flat agents) of one tree
        resolve a single shared marker — the tree is one prefix-cache domain.
        The digest is taken on the base trace id (``conversation_id`` stripped of
        any ``::sa:``/``::fa:`` suffix) and the tree lane, so whichever member
        resolves first mints the same value; the rest reuse it.

        Returns None when the feature is disabled (target=NONE), recording the
        None so callers can look it up unconditionally. ``_recycle_pass`` bumps
        once per fresh tree, so the digest rotates across recycles.

        The ledger survives the WARMUP -> PROFILING boundary (strategies are
        constructed fresh per phase), so a tree continuing across the boundary
        keeps its marker (idempotent reuse) while fresh trees draw a new pass.
        """
        from aiperf.timing.strategies.cache_bust import resolve_tree_marker

        return resolve_tree_marker(
            self._cache_bust_ledger,
            root_correlation_id,
            benchmark_id=self._benchmark_id,
            trajectory_index=trajectory_index,
            conversation_id=conversation_id,
            target=self._cache_bust_target,
        )

    def record_warmup_failure(self, trace_id: str) -> None:
        """Accumulate a terminal warmup credit failure for later reporting.

        Invoked by ``CreditCallbackHandler`` on every WARMUP credit return
        whose final turn carried an error or cancellation. Per-trajectory
        attribution stays alongside the trajectory list itself.
        """
        self._failed_warmup_traces.append(trace_id)

    def report_warmup_failures(self) -> None:
        """Raise TrajectoryWarmupFailedError if any warmup credits failed terminally.

        Called by ``PhaseRunner`` at WARMUP teardown. PROFILING must not start
        with a degraded set of trajectories - mixing successful and failed
        warmup traces would silently bias steady-state metrics.
        """
        if self._failed_warmup_traces:
            raise TrajectoryWarmupFailedError(self._failed_warmup_traces)
