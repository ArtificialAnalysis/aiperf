# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.common.scenario import ScenarioLockError, apply_scenario
from aiperf.config import BenchmarkConfig
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader

MINUTE_MS = 60_000


def build_run(scenario: str | None, dataset: dict[str, Any] | None = None) -> BenchmarkRun:  # fmt: skip
    body = {
        "models": ["served-model"],
        "endpoint": {
            "urls": ["http://localhost:8000/v1/chat/completions"],
            "type": "chat",
            "streaming": True,
            "use_server_token_count": True,
        },
        "datasets": [
            {"name": "main", "type": "public", "dataset": "agentperf_v2", "hf_subset": "kimi-k3.1-pro/sets"}
            | (dataset or {})
        ],
        "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 16, "duration": 7200}],
    }  # fmt: skip
    return BenchmarkRun(
        benchmark_id="test-run",
        cfg=BenchmarkConfig.model_validate(body | ({"scenario": scenario} if scenario else {})),
        artifact_dir=Path("/tmp/aiperf-pause-cap-test"),
    )  # fmt: skip


def pauses_loaded(tmp_path: Path, run: BenchmarkRun, minutes: list[float]) -> list[float | None]:  # fmt: skip
    """The pause before each turn after the first, in minutes, as the loader gives it for a session recorded with
    ``minutes``."""
    turns = [{"messages": [{"role": "user", "content": "first"}], "max_tokens": 32_768}]
    turns += [
        {"messages": [{"role": "user", "content": "next"}], "max_tokens": 32_768, "delay": m * MINUTE_MS}
        for m in minutes
    ]  # fmt: skip
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": turns}))
    loaded = DagJsonlLoader(filename=dataset, run=run).load()[0]
    return [turn.delay / MINUTE_MS for turn in loaded.turns[1:]]


def test_dag_loader_agentperf_v2_cuts_a_recorded_pause_to_30_minutes(
    tmp_path: Path,
) -> None:
    pauses = pauses_loaded(tmp_path, build_run("agentperf-v2"), [10, 30, 31, 193])

    assert pauses == [10, 30, 30, 30]


def test_dag_loader_run_with_no_scenario_keeps_a_long_recorded_pause(
    tmp_path: Path,
) -> None:
    pauses = pauses_loaded(tmp_path, build_run(None), [10, 193])

    assert pauses == [10, 193]


def test_apply_scenario_agentperf_v2_takes_no_pause_cap_from_the_run() -> None:
    run = build_run("agentperf-v2", {"inter_turn_delay_cap_seconds": 600})

    with pytest.raises(ScenarioLockError, match="takes no other cap"):
        apply_scenario(run)
