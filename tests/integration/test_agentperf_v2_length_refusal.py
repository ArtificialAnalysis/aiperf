# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import socket
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
import pytest
from aiohttp import web

from tests.harness.utils import AIPerfCLI
from tests.integration.test_agentperf_v2_run_stop import write_loop_dataset


@pytest.fixture(autouse=True)
def no_margin_before_measuring(monkeypatch: pytest.MonkeyPatch) -> None:
    """These runs last seconds: the scenario's 10 minutes before measuring would leave nothing measured."""
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")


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
    await asyncio.sleep(request.app["reply_after_s"])
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for chunk in REPLY:
        event = {"id": "reply", "object": "chat.completion.chunk", **chunk}
        await response.write(b"data: " + orjson.dumps(event) + b"\n\n")
    await response.write(b"data: [DONE]\n\n")
    return response


async def metrics(request: web.Request) -> web.Response:
    """What the test asks for at this path on its n-th read; 404 for a path it does not name."""
    page = request.app["metrics_pages"].get(request.path)
    request.app["reads"][request.path] += 1
    body = page(request.app["reads"][request.path]) if page else None
    return web.Response(status=404) if body is None else web.Response(body=body, content_type="text/plain")  # fmt: skip


@asynccontextmanager
async def server_with_a_short_context(
    too_long: tuple[str, ...] = TOO_LONG,
    metrics_pages: dict[str, Callable[[int], bytes | None]] | None = None,
    reply_after_s: float = 0.0,
) -> AsyncIterator[str]:
    """A chat server that refuses the prompts in ``too_long`` as vLLM refuses a prompt past its context."""
    app = web.Application()
    app["too_long"] = tuple(too_long)
    app["reply_after_s"] = reply_after_s
    app["metrics_pages"], app["reads"] = metrics_pages or {}, Counter()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/{path:.*metrics}", metrics)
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
async def test_turns_after_a_length_refusal_are_sent_and_counted_as_failed(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=5)

    async with server_with_a_short_context() as url:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {url}
                --server-cannot-report metrics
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

    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    rows = [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]
    # A user past its own slice may replay the session again, for load: those rows are not measured.
    failed = Counter(
        (row["metadata"]["conversation_id"], row["metadata"]["turn_index"])
        for row in rows
        if "error" in row and not row["metadata"]["outside_slice"]
    )
    sent = {
        (row["metadata"]["conversation_id"], row["metadata"]["turn_index"])
        for row in rows
    }
    # The session goes on past its first refusal: its user sends each refused turn once, and the turn after them.
    assert failed == {("session-1", 1): 1, ("session-1", 2): 1, ("session-1", 3): 1}
    assert {("session-1", turn) for turn in range(5)} <= sent
    # Three refusals in 22 requests is past the 1% the scenario allows, so the run is no valid submission.
    reasons = result.json.metadata["submission_invalid_reasons"]
    assert "run_check_failed:failed_requests" in reasons
    # One refusal is enough for that, whatever share of the requests it is.
    assert "run_check_failed:length_refusals" in reasons
    # Said as it happened, and once, though the server refused three.
    assert result.log.count("One refusal makes the run an invalid submission") == 1
    check = next(c for c in result.json.run_checks if c.name == "failed_requests")
    assert "on context overflow" in check.detail


@pytest.mark.integration
@pytest.mark.asyncio
async def test_one_long_session_past_the_context_does_not_stop_the_run_as_a_dead_server(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=30)
    # 26 turns in a row of one session: more than the 20 failures in a row that stop a run, over more than 10 s.
    too_long = tuple(f"turn 1.{turn}" for turn in range(2, 28))

    async with server_with_a_short_context(too_long) as url:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {url}
                --server-cannot-report metrics
                --endpoint-type chat
                --streaming
                --use-server-token-count
                --concurrency 2
                --benchmark-duration 170
                --ui none
            """,
            timeout=240.0,
            assert_success=False,
        )

    # The server answered every other request, so it is alive: the run goes to its end and the checks judge it.
    assert result.json.run_stop is None
    assert result.json.loop_run.window.ended_by == "slices"
    reasons = result.json.metadata["submission_invalid_reasons"]
    assert "run_check_failed:failed_requests" in reasons
    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    rows = [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]
    refused = {
        row["metadata"]["turn_index"]
        for row in rows
        if "error" in row and not row["metadata"]["outside_slice"]
    }
    assert refused == set(range(2, 28))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_first_request_refused_for_length_does_not_hold_the_start(
    cli: AIPerfCLI, tmp_path: Path
) -> None:
    dataset = tmp_path / "loop.dag.jsonl"
    write_loop_dataset(dataset, sessions=4, turns=5)
    # The first user's session starts past the server's context: its first request and the three after it.
    too_long = tuple(f"turn 0.{turn}" for turn in range(4))

    async with server_with_a_short_context(too_long) as url:
        result = await cli.run(
            f"""
            aiperf profile
                --scenario agentperf-v2
                --input-file {dataset}
                --custom-dataset-type dag_jsonl
                --model test-model
                --url {url}
                --server-cannot-report metrics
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

    requests_file = next(result.artifacts_dir.glob("**/profile_export.jsonl"))
    rows = [orjson.loads(line) for line in requests_file.read_bytes().splitlines()]
    measured_refusals = {
        row["metadata"]["turn_index"]
        for row in rows
        if "error" in row
        and row["metadata"]["conversation_id"] == "session-0"
        and not row["metadata"]["outside_slice"]
    }
    # The refused first request is the user's first reply. The refused turns after it are measured, in its slice:
    # sent in the first's place, one by one, they would all have gone out before measuring started.
    assert measured_refusals == {1, 2, 3}
    assert result.json.loop_run.slice_turns_before_measuring == [1, 1]
    assert result.json.run_stop is None
