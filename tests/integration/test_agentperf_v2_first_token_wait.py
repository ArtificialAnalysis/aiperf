# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
import pytest
from aiohttp import web

from tests.harness.utils import AIPerfCLI
from tests.integration.test_agentperf_v2_length_refusal import REPLY, run_against
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset

# Each reply opens with a chunk that names the role and holds no token.
ROLE_CHUNK = {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}
SILENT_TURN = "turn 1.2"


@asynccontextmanager
async def server_silent_in_one_reply(
    after_chunks: int, silent_s: float
) -> AsyncIterator[str]:
    """A chat server that goes silent for ``silent_s`` after that many chunks of its reply to ``SILENT_TURN``."""

    async def chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        asked = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for sent, chunk in enumerate((ROLE_CHUNK, *REPLY)):
            if sent == after_chunks and asked.endswith(SILENT_TURN):
                await asyncio.sleep(silent_s)
            event = {"id": "reply", "object": "chat.completion.chunk", **chunk}
            await response.write(b"data: " + orjson.dumps(event) + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AIPERF_LOOP_FIRST_TOKEN_WAIT_CAP_SECONDS", "2")
    path = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(path, sessions=4, turns=5)
    return path


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_that_stops_answering_while_measuring_stops_the_run_with_its_results(
    cli: AIPerfCLI, dataset: Path
) -> None:
    async with server_silent_in_one_reply(after_chunks=1, silent_s=3600) as url:
        result = await run_against(cli, dataset, url)

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "first_token_wait_cap"
    window = result.json.loop_run.window
    assert window.ended_by == "stop"
    # Well before the 60 s the run may take.
    assert (window.end_ns - window.start_ns) / 1e9 < 40
    assert any(row.error is None for row in result.jsonl)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_long_silence_after_the_first_token_does_not_stop_the_run(
    cli: AIPerfCLI, dataset: Path
) -> None:
    # The role and one token, then nothing for longer than the cap and a check or two.
    async with server_silent_in_one_reply(after_chunks=2, silent_s=25) as url:
        result = await run_against(cli, dataset, url)

    assert result.json is not None, result.log[-3000:]
    assert result.json.run_stop is None
    assert result.json.loop_run.window.ended_by == "slices"
    assert all(row.error is None for row in result.jsonl)
    longest_s = max(
        (row.metadata.request_end_ns - row.metadata.request_start_ns) / 1e9
        for row in result.jsonl
    )
    assert longest_s >= 25
