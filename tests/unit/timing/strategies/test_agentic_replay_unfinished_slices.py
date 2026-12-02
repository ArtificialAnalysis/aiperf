# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the unfinished-slices signal of a loop scenario run."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.common.scenario.base import LoopRules, ScenarioViolation
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.phase_orchestrator import PhaseOrchestrator
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import TrajectorySource


def _strategy_state(is_loop: bool, phase: CreditPhase, lanes: set[int]) -> object:
    return SimpleNamespace(
        _is_loop=is_loop, config=SimpleNamespace(phase=phase), _lanes_in_slice=lanes
    )


@pytest.mark.parametrize(
    "is_loop, phase, lanes, expected",
    [
        param(True, CreditPhase.PROFILING, {0, 3}, 2, id="loop_profiling_unfinished"),
        param(True, CreditPhase.PROFILING, set(), 0, id="loop_profiling_finished"),
        param(True, CreditPhase.WARMUP, set(), None, id="loop_warmup"),
        param(False, CreditPhase.PROFILING, set(), None, id="no_loop"),
    ],
)  # fmt: skip
def test_unfinished_slices_counts_lanes_still_in_their_slice(
    is_loop: bool, phase: CreditPhase, lanes: set[int], expected: int | None
) -> None:
    state = _strategy_state(is_loop, phase, lanes)
    assert AgenticReplayStrategy.unfinished_slices.fget(state) == expected


def _loop_dataset() -> DatasetMetadata:
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=name,
                turns=[
                    TurnMetadata(timestamp_ms=start_ms),
                    TurnMetadata(timestamp_ms=start_ms + 30_000.0),
                    TurnMetadata(timestamp_ms=start_ms + 60_000.0),
                ],
            )
            for name, start_ms in (("a", 0.0), ("b", 60_000.0))
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@pytest.mark.parametrize(
    "duration_sec, warns",
    [
        param(60.0, True, id="duration_shorter_than_slice"),
        param(1000.0, False, id="duration_fits_slice"),
        param(None, False, id="no_duration"),
    ],
)  # fmt: skip
def test_loop_layout_warns_when_slices_cannot_finish(
    caplog: pytest.LogCaptureFixture, duration_sec: float | None, warns: bool
) -> None:
    with caplog.at_level(logging.WARNING, logger="aiperf.timing.trajectory_source"):
        TrajectorySource(
            dataset_metadata=_loop_dataset(),
            dataset_sampler=MagicMock(),
            concurrency=1,
            random_seed=1,
            loop=LoopRules(
                burn_in_seconds=10,
                ramp_seconds=5,
                set_hours=(1,),
                longest_pass_seconds=1000,
            ),
            expected_duration_sec=duration_sec,
        )

    assert ("slices may not finish" in caplog.text) is warns


def test_loop_layout_wraps_roots_without_dataset_wrap_opt_in() -> None:
    source = TrajectorySource(
        dataset_metadata=_loop_dataset(),
        dataset_sampler=MagicMock(),
        concurrency=8,
        random_seed=1,
        loop=LoopRules(
            burn_in_seconds=10,
            ramp_seconds=5,
            set_hours=(1,),
            longest_pass_seconds=1000,
        ),
        allow_dataset_wrap=False,
        cache_bust_enabled=False,
        expected_duration_sec=600.0,
    )

    assert len(source._loop_lanes) == 8


def _run(scenario: str | None, flags: list[str], as_dict: bool) -> object:
    violations = [
        ScenarioViolation(flag=flag, current_value=1, required_value=2, message="m")
        for flag in flags
    ]
    outcome = SimpleNamespace(violations=violations)
    if as_dict:
        outcome = {"violations": [v.model_dump() for v in violations]}
    return SimpleNamespace(
        cfg=SimpleNamespace(scenario=scenario),
        resolved=SimpleNamespace(scenario_outcome=outcome),
    )


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize(
    "scenario, flags, uses_loop, flagged",
    [
        param("agentperf-v2", [], True, False, id="clean_run"),
        param("agentperf-v2", ["--streaming"], True, True, id="other_violation"),
        param("agentperf-v2", ["--input-file (loader)"], False, True, id="other_loader"),
        param("agentperf-v2", ["--ignore-trace-delays"], False, True, id="trace_delays_ignored"),
        param("inferencex-agentx-mvp", ["--streaming"], False, False, id="blocking_scenario"),
        param(None, [], False, False, id="no_scenario"),
    ],
)  # fmt: skip
def test_phase_orchestrator_loop_and_wrap_follow_scenario_flags(
    scenario: str | None,
    flags: list[str],
    uses_loop: bool,
    flagged: bool,
    as_dict: bool,
) -> None:
    run = _run(scenario, flags, as_dict)
    orchestrator = SimpleNamespace(
        warning=MagicMock(),
        _scenario_violation_flags=PhaseOrchestrator._scenario_violation_flags,
    )

    loop = PhaseOrchestrator._scenario_loop(orchestrator, run)

    assert (loop is not None) is uses_loop
    assert PhaseOrchestrator._scenario_flagged(orchestrator, run) is flagged
