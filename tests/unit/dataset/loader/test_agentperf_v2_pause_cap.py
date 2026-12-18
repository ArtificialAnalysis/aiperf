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


OWN_FILE = {"type": "file", "path": "own.dag.jsonl", "format": "dag_jsonl"}


def build_run(scenario: str | None, dataset: dict[str, Any] | None = None) -> BenchmarkRun:  # fmt: skip
    """A run of the published dataset, or of a file of the user's own when ``dataset`` is ``OWN_FILE``."""
    body = {
        "models": ["served-model"],
        "endpoint": {
            "urls": ["http://localhost:8000/v1/chat/completions"],
            "type": "chat",
            "streaming": True,
            "use_server_token_count": True,
        },
        "datasets": [
            {"name": "main"} | OWN_FILE
            if dataset is OWN_FILE
            else {"name": "main", "type": "public", "dataset": "agentperf_v2", "hf_subset": "kimi-k3.1-pro/sets"}
            | (dataset or {})
        ],
        "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 16, "duration": 7200}],
    }  # fmt: skip
    run = BenchmarkRun(
        benchmark_id="test-run",
        cfg=BenchmarkConfig.model_validate(body | ({"scenario": scenario} if scenario else {})),
        artifact_dir=Path("/tmp/aiperf-pause-cap-test"),
    )  # fmt: skip
    if dataset is OWN_FILE:
        # The resolver chain, which these tests skip, detects a file's loader.
        run.resolved.dataset_types = {"main": "dag_jsonl"}
    return run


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


def test_dag_loader_agentperf_v2_cuts_a_pause_in_a_file_of_the_users_own(
    tmp_path: Path,
) -> None:
    run = build_run("agentperf-v2", OWN_FILE)
    apply_scenario(run)

    assert pauses_loaded(tmp_path, run, [10, 193]) == [10, 30]


def test_apply_scenario_agentperf_v2_applied_again_to_a_file_run_is_not_refused() -> (
    None
):
    # A config that is read a second time must not meet a cap the scenario wrote into it the first.
    run = build_run("agentperf-v2", OWN_FILE)

    apply_scenario(run)
    apply_scenario(run)

    assert run.cfg.get_default_dataset().inter_turn_delay_cap_seconds is None


def test_dag_loader_agentperf_v2_cut_pause_leaves_the_turns_place_on_the_loop(
    tmp_path: Path,
) -> None:
    turns = [
        {"messages": [{"role": "user", "content": "first"}], "max_tokens": 32_768, "timestamp": 0},
        {"messages": [{"role": "user", "content": "next"}], "max_tokens": 32_768, "timestamp": 2_000_000, "delay": 193 * MINUTE_MS},
    ]  # fmt: skip
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": turns}))

    loaded = DagJsonlLoader(filename=dataset, run=build_run("agentperf-v2")).load()[0]

    assert loaded.turns[1].delay == 30 * MINUTE_MS
    assert loaded.turns[1].timestamp == 2_000_000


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
