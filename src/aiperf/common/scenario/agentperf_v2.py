# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import CacheBustTarget
from aiperf.common.scenario.base import DeadServerStop, LoopRules, ScenarioSpec
from aiperf.plugin.enums import TimingMode

AGENTPERF_V2 = ScenarioSpec(
    name="agentperf-v2",
    timing_mode=TimingMode.AGENTIC_REPLAY,
    require_ignore_eos=False,
    require_streaming=True,
    forbid_ignore_trace_delays=True,
    forbid_input_truncation=True,
    # The loop replays each recorded pause as it was, up to 30 minutes, and a run sets no cap of its own.
    forbid_inter_turn_delay_cap=True,
    inter_turn_delay_cap_seconds=1800,
    # Each moves a limit the run is held to, or changes what is sent after a failure or in a message.
    invalidating_settings=(
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS",
        "AIPERF_LOOP_MEASURE_MARGIN_SECONDS",
        "AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT",
        "AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS",
        "AIPERF_ENDPOINT_FORCE_CONTENT_PARTS",
        "AIPERF_DAG_FAIL_FAST",
    ),
    require_loader=("agentperf_v2", "dag_jsonl"),
    # The dataset loader checks each file against the published manifest; a file of one's own is not checked.
    published_loader="agentperf_v2",
    min_benchmark_duration_seconds=1,
    default_benchmark_duration_seconds=43200,
    default_trajectory_start_min_ratio=0.0,
    default_trajectory_start_max_ratio=1.0,
    require_cache_bust=CacheBustTarget.FIRST_TURN_PREFIX,
    run_checks=True,
    model_settings_dir="agentperf_v2_models",
    # Pooled speed is worked out from the per-request file.
    require_request_records=True,
    # The recording sets what is sent and when; the submitter sets the user count and where to send it.
    fixed_run_shape=True,
    # Reply length and the cap checks compare with the recording's counts, which a server made.
    require_server_token_count=True,
    require_engine_metrics=True,
    require_cached_tokens=True,
    # The recorded requests are chat requests.
    allowed_endpoint_types=("chat",),
    # A server may need a switch to reason as the recording did; every other field is the dataset's or pinned.
    allowed_extra_inputs=("chat_template_kwargs",),
    system_idle_gap_cap_seconds=0.0,
    loop=LoopRules(
        burn_in_seconds=0,
        measure_after_first_replies=True,
        measure_margin_seconds=600,
        measure_for_seconds=3600,
        measure_for_from_users=16,
        measure_wait_cap_seconds=1800,
        dead_server_stop=DeadServerStop(
            failures_in_a_row=20,
            failures_in_a_row_per_user=2,
            min_failing_seconds=10,
            span_seconds=120,
            span_min_requests=20,
            span_min_requests_per_user=2,
            span_failed_share=0.5,
        ),
        pause_after_failure_seconds=1,
        # A server that cannot hold the long prompts fails them; it does not skip them.
        length_refusal_ends_session=False,
        set_hours=(16, 32, 64),
        longest_pass_seconds=4500,
    ),
)
