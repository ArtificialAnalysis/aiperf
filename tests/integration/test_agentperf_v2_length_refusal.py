# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
import pytest
from aiohttp import web

from tests.harness.utils import AIPerfCLI, AIPerfResults
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset

# The server holds every prompt but these three, which follow one another in one session.
TOO_LONG = ("turn 1.1", "turn 1.2", "turn 1.3")
REFUSAL = {
    "error": {
        "message": "This model's maximum context length is 262144 tokens. However, your request has 300000 input "
        "tokens. Please reduce the length of the input messages.",
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
}
REPLY = (
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {
        "choices": [],
        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
    },
)


async def chat(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    asked = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
    # A session's first prompt has the run's cache marker before the recorded text.
    if asked.endswith(request.app["too_long"]):
        return web.json_response(REFUSAL, status=400)
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for chunk in REPLY:
        event = {"id": "reply", "object": "chat.completion.chunk", **chunk}
        await response.write(b"data: " + orjson.dumps(event) + b"\n\n")
    await response.write(b"data: [DONE]\n\n")
    return response


@asynccontextmanager
async def server_with_a_short_context(
    too_long: tuple[str, ...] = TOO_LONG,
) -> AsyncIterator[str]:
    """A chat server that refuses the prompts in ``too_long`` as vLLM refuses a prompt past its context."""
    app = web.Application()
    app["too_long"] = tuple(too_long)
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


async def run_against(cli: AIPerfCLI, dataset: Path, url: str) -> AIPerfResults:
    return await cli.run(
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
            --benchmark-duration 60
            --ui none
        """,
        timeout=120.0,
        assert_success=False,
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_length_refusal_stops_the_run_and_writes_its_result(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=5)

    async with server_with_a_short_context() as url:
        result = await run_against(cli, dataset, url)

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "context_overflow"
    assert "maximum context length is 262144 tokens" in result.json.run_stop.detail


@pytest.mark.integration
@pytest.mark.asyncio
async def test_first_request_refused_for_length_stops_the_run_before_measuring(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=5)

    # The first user's first request is past the server's context.
    async with server_with_a_short_context(("turn 0.0",)) as url:
        result = await run_against(cli, dataset, url)

    assert result.exit_code == 1
    assert result.json is not None
    assert result.json.run_stop.reason == "context_overflow"
    assert result.json.loop_run.window is None
