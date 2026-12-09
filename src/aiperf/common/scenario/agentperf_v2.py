# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import CacheBustTarget
from aiperf.common.scenario.base import LoopRules, ScenarioSpec
from aiperf.plugin.enums import TimingMode

AGENTPERF_V2_FREE_REPLAY = ScenarioSpec(
    name="agentperf-v2-free-replay",
    timing_mode=TimingMode.AGENTIC_REPLAY,
    require_ignore_eos=False,
    forbid_ignore_eos=True,
    allowed_endpoint_types=("chat",),
    require_streaming=True,
    forbid_ignore_trace_delays=True,
    forbid_input_truncation=True,
    require_loader=("agentperf_v2", "dag_jsonl"),
    min_benchmark_duration_seconds=1,
    default_benchmark_duration_seconds=43200,
    default_trajectory_start_min_ratio=0.0,
    default_trajectory_start_max_ratio=1.0,
    require_cache_bust=CacheBustTarget.FIRST_TURN_PREFIX,
    run_checks=True,
    system_idle_gap_cap_seconds=0.0,
    loop=LoopRules(
        burn_in_seconds=0,
        measure_after_first_replies=True,
        measure_for_seconds=3600,
        measure_for_from_users=16,
        measure_wait_cap_seconds=1800,
        set_hours=(16, 32, 64),
        longest_pass_seconds=4500,
    ),
)

# The Dec 8 name for free replay
AGENTPERF_V2 = AGENTPERF_V2_FREE_REPLAY.model_copy(update={"name": "agentperf-v2"})

AGENTPERF_V2_FIXED_REPLAY = AGENTPERF_V2_FREE_REPLAY.model_copy(
    update={
        "name": "agentperf-v2-fixed-replay",
        "require_ignore_eos": True,
        "forbid_ignore_eos": False,
        "fixed_replay": True,
        "allowed_endpoint_types": ("chat", "rendered_chat"),
    }
)
