# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import itertools
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
import pytest
from aiohttp import web

from tests.harness.utils import AIPerfCLI
from tests.integration.test_agentperf_v2_length_refusal import REPLY
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset

ANSWERED = 12
DURATION_S = 600
SESSIONS, TURNS = 4, 60


async def chat(request: web.Request) -> web.StreamResponse:
    if next(request.app["seen"]) > ANSWERED:
        return web.json_response({"error": {"message": "server is gone"}}, status=500)
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for chunk in REPLY:
        event = {"id": "reply", "object": "chat.completion.chunk", **chunk}
        await response.write(b"data: " + orjson.dumps(event) + b"\n\n")
    await response.write(b"data: [DONE]\n\n")
    return response


@asynccontextmanager
async def server_that_dies() -> AsyncIterator[str]:
    """A chat server that answers the first ``ANSWERED`` requests and fails every one after."""
    app = web.Application()
    app["seen"] = itertools.count(1)
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_that_dies_mid_run_is_aborted_by_the_failed_request_threshold(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=SESSIONS, turns=TURNS)

    started = time.monotonic()
    async with server_that_dies() as url:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {url}
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration {DURATION_S}
                --failed-request-threshold 0.01
                --ui none
            """,
            timeout=180.0,
            assert_success=False,
        )
    elapsed_s = time.monotonic() - started

    assert result.json is not None
    assert result.json.was_cancelled is True
    assert "run_cancelled" in result.json.metadata["submission_invalid_reasons"]
    # Each user's slice is 120 turns, a failed one followed by a 1 s pause: only the abort ends the run this soon.
    assert elapsed_s < 60
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    rows = [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]
    assert any("error" in row for row in rows)
    assert len(rows) < SESSIONS * TURNS
