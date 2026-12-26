# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from tests.harness.utils import AIPerfCLI


def write_loop_dataset(
    path: Path, sessions: int = 4, turns: int = 3, first_turns_reach_cap: bool = False
) -> None:
    """Sessions laid end to end on one timeline, two seconds per turn.

    The mock server picks each reply's length from its prompt, which differs from run to run, so whether any
    reply reaches its cap is chance. ``first_turns_reach_cap`` asks for at least the cap on each session's first.
    """
    reach_cap = {"extra": {"min_tokens": 16}} if first_turns_reach_cap else {}
    lines = [
        orjson.dumps(
            {
                "session_id": f"session-{s}",
                "turns": [
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": f"turn {s}.{t}"}],
                        "max_tokens": 16,
                        "delay": 100,
                        "timestamp": 2000 * (s * turns + t),
                    }
                    | (reach_cap if t == 0 else {})
                    for t in range(turns)
                ],
            }
        )
        for s in range(sessions)
    ]
    path.write_bytes(b"\n".join(lines) + b"\n")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_first_reply_cap_writes_result_with_reason(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset)
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "2")

    # First tokens take 30 s, so no first reply is back at the 2 s cap.
    async with mock_server_factory(ttft=30_000, workers=1) as server:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration 60
                --ui none
            """,
            timeout=120.0,
            assert_success=False,
        )

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "first_reply_cap"
    # The limit was set through the environment, which the command does not show: the results name it.
    assert result.json.metadata["changed_settings"][
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS"
    ] == {"value": 2.0, "default": 1800}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_first_replies_longer_than_the_cap_do_not_stop_a_timed_run(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=32, first_turns_reach_cap=True)
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "4")
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_FOR_SECONDS", "5")

    # A first token comes at once and a whole reply takes 8 s, so at the 4 s cap no first reply has ended.
    async with mock_server_factory(ttft=100, itl=500, workers=1) as server:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {server.url}
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 16
                --benchmark-duration 15
                --ui none
            """,
            timeout=120.0,
            assert_success=False,
        )

    # The run is cut off while the server settles, before it measures, so only the log and the requests tell.
    assert "every lane has had a first token, with 16 first replies" in result.log
    assert "turns held until then over 60 s" in result.log
    assert "not settled" not in result.log
    assert len(result.jsonl) >= 16
    assert all(row.error is None for row in result.jsonl)
