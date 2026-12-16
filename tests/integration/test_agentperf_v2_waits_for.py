# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A main agent and a subagent that take turns, through the whole client."""

from pathlib import Path

import orjson
import pytest

from tests.harness.utils import AIPerfCLI

SESSIONS = 3


def write_taking_turns(path: Path) -> None:
    """In each session the main agent starts a subagent, waits for its first answer, gives it more work and joins it.
    The turn that waits for the first answer also joins a second subagent, ``aux``.

    The second of two users starts 140 s into the 280: 40 s into session 1, whose main agent is waiting."""

    def turn(at_s: float, name: str, i: int, waits_for: tuple[str, int] | None = None):
        out = {
            "model": "test-model",
            "messages": [{"role": "user", "content": f"{name} {i}"}],
            "max_tokens": 16,
            "delay": 100,
            "timestamp": at_s * 1000,
        }
        if waits_for:
            session_id, awaited = waits_for
            out["waits_for"] = [{"session_id": session_id, "turn": awaited}]
        return out

    lines = []
    for s in range(SESSIONS):
        t, main, sub, aux = s * 100, f"main-{s}", f"sub-{s}", f"aux-{s}"
        spawns = [{"children": [sub], "join_at": 3}, {"children": [aux], "join_at": 1}]
        start = turn(t, main, 0) | {"spawns": spawns}
        lines.append(
            {
                "session_id": main,
                "turns": [
                    start,
                    turn(t + 50, main, 1, (sub, 1)),
                    turn(t + 55, main, 2),
                    turn(t + 80, main, 3),
                ],
            }
        )
        lines.append(
            {
                "session_id": sub,
                "turns": [
                    turn(t + 2, sub, 0),
                    turn(t + 45, sub, 1),
                    turn(t + 60, sub, 2, (main, 2)),
                    turn(t + 70, sub, 3),
                ],
            }
        )
        lines.append({"session_id": aux, "turns": [turn(t + 47, aux, 0)]})
    path.write_bytes(b"\n".join(map(orjson.dumps, lines)) + b"\n")


async def replay(cli: AIPerfCLI, dataset: Path, url: str, users: int = 2) -> list[dict]:
    """The run's per-request rows. The run ends by itself, once every user has finished its own part.

    The mock server does not report all that a valid run needs, so the run overrides what would refuse it.
    """
    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {url}
            --server-metrics {url}/vllm/metrics
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency {users}
            --benchmark-duration 100
            --unsafe-override
            --ui none
        """,
        timeout=150.0,
        assert_success=False,
    )
    assert result.json.loop_run.window.ended_by == "slices"
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    return [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]


WAITS = {("main", 1): [("sub", 1), ("aux", 0)], ("sub", 2): [("main", 2)]}
"""What each turn waits for, or joins."""


def gaps_after_what_was_awaited(rows: list[dict]) -> list[tuple[float, bool]]:
    """For each turn that waited, the seconds from the end of the last request it waited for, and whether one named in
    its ``waits_for`` had failed at that time."""
    sent = {
        (
            row["metadata"]["root_correlation_id"],
            row["metadata"]["conversation_id"].rsplit("-", 1)[0],
            row["metadata"]["turn_index"],
        ): row
        for row in rows
    }
    gaps = []
    for (root, session, turn), row in sent.items():
        awaited = [sent.get((root, *key)) for key in WAITS.get((session, turn), ())]
        if awaited and None not in awaited:
            last = max(awaited, key=lambda a: a["metadata"]["request_end_ns"])
            gap_ns = row["metadata"]["request_start_ns"] - last["metadata"]["request_end_ns"]  # fmt: skip
            gaps.append((gap_ns / 1e9, last is awaited[0] and bool(last.get("error"))))
    return gaps


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("error_rate", [0, 20])
async def test_turn_goes_out_when_the_request_it_waits_for_has_ended(
    cli: AIPerfCLI,
    mock_server_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_rate: int,
) -> None:
    """Also when some requests fail: a failed request has ended, so nobody is left waiting for it."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")
    dataset = tmp_path / "loop.dag.jsonl"
    write_taking_turns(dataset)

    async with mock_server_factory(
        ttft=300, workers=1, error_rate=error_rate
    ) as server:
        rows = await replay(cli, dataset, server.url)

    in_session_1 = [r["metadata"] for r in rows if r["metadata"]["conversation_id"].startswith("main-1")]  # fmt: skip
    assert min(in_session_1, key=lambda m: m["request_start_ns"])["turn_index"] == 1
    gaps = gaps_after_what_was_awaited(rows)
    assert len(gaps) >= SESSIONS
    # A user pauses a second after a failed request.
    assert all(gap_s >= (0.9 if failed else 0) for gap_s, failed in gaps)
    assert max(gap_s for gap_s, _ in gaps) < (3 if error_rate else 2)
