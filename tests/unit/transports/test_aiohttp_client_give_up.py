# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long nothing has arrived for an open request, and what giving up on one leaves behind."""

import asyncio
import time

import pytest
from aiohttp import web
from pytest import approx, param

from aiperf.common.constants import GIVE_UP, NANOS_PER_SECOND
from aiperf.common.models import RequestRecord, SSEMessage
from aiperf.transports.aiohttp_client import AioHttpClient
from tests.unit.transports.test_finite_transport_boundaries import _serve_http


@pytest.fixture
def open_request():
    """Starts a request whose reply stops after its first part, and cancels it with a message."""

    async def cancel_with(message: str | None):
        sent_first_part, test_over = asyncio.Event(), asyncio.Event()

        async def handler(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices": []}\n\n')
            await test_over.wait()
            return response

        async def first_part(ttft_ns: int, message: object) -> bool:
            sent_first_part.set()
            return True

        client = AioHttpClient(timeout=30)
        try:
            async with _serve_http(handler) as url:
                task = asyncio.create_task(
                    client.post_request(url, b"{}", {}, first_token_callback=first_part)
                )
                await asyncio.wait_for(sent_first_part.wait(), timeout=5)
                assert client.silent_ns(task) < 30 * NANOS_PER_SECOND
                task.cancel(msg=message)
                try:
                    return await task
                finally:
                    test_over.set()
                    assert client.silent_ns(task) is None
        finally:
            await client.close()

    return cancel_with


@pytest.mark.asyncio
async def test_post_request_given_up_on_returns_a_failed_record_with_what_arrived(
    open_request,
) -> None:
    record = await open_request(GIVE_UP)

    assert record.error.type == "TimeoutError"
    assert record.cancellation_perf_ns is None
    assert len(record.responses) == 1
    assert record.end_perf_ns > record.responses[0].perf_ns


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arrived, silent_s",
    [
        param([], 60, id="nothing-since-it-was-sent"),
        param([(50, 'data: {"choices": []}')], 50, id="one-part"),
        param([(50, 'data: {"choices": []}'), (5, ": ping")], 50, id="then-only-a-comment"),
    ],
)  # fmt: skip
async def test_silent_ns_counts_from_the_last_data(
    arrived: list[tuple[int, str]], silent_s: int
) -> None:
    client, task = AioHttpClient(timeout=30), asyncio.current_task()
    now = time.perf_counter_ns()
    client._open_records[task] = RequestRecord(
        start_perf_ns=now - 60 * NANOS_PER_SECOND,
        responses=[
            SSEMessage.parse(message, now - ago_s * NANOS_PER_SECOND)
            for ago_s, message in arrived
        ],
    )

    assert client.silent_ns(task) / NANOS_PER_SECOND == approx(silent_s, abs=1)
    await client.close()


@pytest.mark.asyncio
async def test_post_request_cancelled_raises(open_request) -> None:
    with pytest.raises(asyncio.CancelledError):
        await open_request(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("then_cancelled", [False, True])
async def test_giving_up_on_an_error_answer_that_stalls(then_cancelled: bool) -> None:
    """The record keeps the server's error code. A real cancellation at the same time still cancels."""
    test_over = asyncio.Event()

    async def handler(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(status=503)
        await response.prepare(request)
        await test_over.wait()
        return response

    client = AioHttpClient(timeout=30)
    try:
        async with _serve_http(handler) as url:
            task = asyncio.create_task(client.post_request(url, b"{}", {}))
            async with asyncio.timeout(5):
                while not any(r.status for r in client._open_records.values()):
                    await asyncio.sleep(0.01)
            task.cancel(msg=GIVE_UP)
            if then_cancelled:
                task.cancel()
            try:
                record = await task
                assert not then_cancelled
                assert (record.error.type, record.error.code) == ("TimeoutError", 503)
            except asyncio.CancelledError:
                assert then_cancelled
            finally:
                test_over.set()
    finally:
        await client.close()
