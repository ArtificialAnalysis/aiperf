# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import CacheBustTarget
from aiperf.common.scenario.base import LoopRules, ScenarioSpec
from aiperf.plugin.enums import TimingMode

AGENTPERF_V2 = ScenarioSpec(
    name="agentperf-v2",
    timing_mode=TimingMode.AGENTIC_REPLAY,
    require_ignore_eos=False,
    require_streaming=True,
    forbid_ignore_trace_delays=True,
    forbid_input_truncation=True,
    require_loader=("agentperf_v2", "dag_jsonl"),
    min_benchmark_duration_seconds=1,
    default_benchmark_duration_seconds=43200,
    default_trajectory_start_min_ratio=0.0,
    default_trajectory_start_max_ratio=1.0,
    require_cache_bust=CacheBustTarget.FIRST_TURN_PREFIX,
    record_capped_replies=True,
    # Pooled speed is worked out from the per-request file.
    require_request_records=True,
    system_idle_gap_cap_seconds=0.1,
    # The benchmark duration already bounds the run, and one reply can take longer than the stall limit.
    environment_defaults={"RECORD": {"PROGRESS_STALL_TIMEOUT": 0}},
    loop=LoopRules(
        burn_in_seconds=0,
        measure_after_first_replies=True,
        settle_from_first_tokens=True,
        settle_seconds=900,
        spread_held_seconds=60,
        measure_for_from_users=16,
        measure_wait_cap_seconds=1800,
        first_token_wait_cap_seconds=900,
        open_request_silence_seconds=900,
        pause_after_failure_seconds=1,
        # A server that cannot take the dataset's prompts is not allowed.
        stop_on_length_refusal=True,
        set_hours=(16, 32, 64),
        longest_pass_seconds=4500,
    ),
)
