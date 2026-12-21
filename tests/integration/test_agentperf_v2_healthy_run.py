# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest

from tests.harness.utils import AIPerfCLI, AIPerfMockServer

SESSIONS = 4
TURNS = 5
MAX_TOKENS = 16


@pytest.mark.integration
@pytest.mark.asyncio
async def test_healthy_run_writes_its_results_and_describes_every_request(
    cli: AIPerfCLI, aiperf_mock_server: AIPerfMockServer, tmp_path: Path
) -> None:
    # Sessions laid end to end on one timeline, two seconds per turn, each turn with its own recorded sizes.
    dataset = tmp_path / "loop.dag.jsonl"
    dataset.write_bytes(
        b"\n".join(
            orjson.dumps(
                {
                    "session_id": f"session-{session}",
                    "turns": [
                        {
                            "model": "test-model",
                            "messages": [
                                {"role": "user", "content": f"turn {session}.{turn}"}
                            ],
                            "max_tokens": MAX_TOKENS,
                            "input_tokens": 100 + turn,
                            "output_tokens": 10 + turn,
                            "delay": 100,
                            "timestamp": 2000 * (session * TURNS + turn),
                        }
                        for turn in range(TURNS)
                    ],
                }
            )
            for session in range(SESSIONS)
        )
    )

    result = await cli.run(
        f"""
        aiperf profile
            --scenario agentperf-v2
            --input-file {dataset}
            --custom-dataset-type dag_jsonl
            --model test-model
            --url {aiperf_mock_server.url}
            --endpoint-type chat
            --streaming
            --use-server-token-count
            --concurrency 2
            --benchmark-duration 30
            --ui none
        """,
        timeout=60.0,
    )

    assert result.json is not None
    assert result.json.was_cancelled is False
    assert result.request_count > 0
    requests = [record.metadata for record in result.jsonl]
    assert {request.lane for request in requests} == {0, 1}
    for request in requests:
        assert request.recorded_tokens.input == 100 + request.turn_index
        assert request.recorded_tokens.output == 10 + request.turn_index
        assert request.reply_end.max_tokens == MAX_TOKENS
        assert request.reply_end.finish_reason is not None
