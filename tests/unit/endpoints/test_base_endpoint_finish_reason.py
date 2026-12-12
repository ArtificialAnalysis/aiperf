# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.common.models import RequestRecord
from aiperf.common.models.record_models import SSEMessage
from aiperf.endpoints.base_endpoint import BaseEndpoint

DONE = "data: [DONE]"
KEEP_ALIVE = ": ping"


def chunk(finish: Any = None, choices: Any = None, **more: Any) -> str:
    """One stream message of a chat reply; ``choices`` replaces its usual one choice."""
    body = {"id": "c", "object": "chat.completion.chunk", **more}
    body["choices"] = (
        [{"index": 0, "delta": {"content": "x"}, "finish_reason": finish}]
        if choices is None
        else choices
    )
    return "data: " + orjson.dumps(body).decode()


USAGE = chunk(choices=[], usage={"completion_tokens": 5})


def finish_reason_of(*messages: str) -> str | None:
    record = RequestRecord(
        start_perf_ns=0,
        responses=[SSEMessage.parse(raw, at + 1) for at, raw in enumerate(messages)],
    )
    return BaseEndpoint.extract_finish_reason(None, record)


@pytest.mark.parametrize(
    ("messages", "found"),
    [
        param([chunk(), chunk("stop"), USAGE, DONE], "stop", id="finish-usage-done"),
        param([chunk(), chunk("length"), DONE], "length", id="finish-done"),
        param([chunk(), chunk(), USAGE, DONE], None, id="none-sent"),
        param([chunk(), chunk("stop"), USAGE, KEEP_ALIVE, KEEP_ALIVE, DONE], "stop", id="keep-alives-after-the-usage"),
        param([chunk(), chunk("length"), chunk(choices=[], nvext={"a": 1}), KEEP_ALIVE, USAGE, DONE], "length", id="a-routers-messages-before-the-usage"),
    ],
)  # fmt: skip
def test_extract_finish_reason_is_found_past_messages_that_carry_no_choices(
    messages: list[str], found: str | None
) -> None:
    assert finish_reason_of(*messages) == found


@pytest.mark.parametrize(
    "odd",
    [
        param(chunk(1), id="a-number"),
        param(chunk({"type": "length"}), id="an-object"),
        param(chunk(choices=["not an object"]), id="a-choice-that-is-not-an-object"),
    ],
)
def test_extract_finish_reason_value_that_is_not_text_reads_as_none(odd: str) -> None:
    # It must not raise, or the reply it ends is recorded as a failed request.
    assert finish_reason_of(chunk(), odd, USAGE, DONE) is None


def test_extract_finish_reason_far_from_the_end_of_a_long_tail_is_not_searched_for() -> (
    None
):
    tail = [KEEP_ALIVE] * 40

    assert finish_reason_of(chunk("stop"), *tail, DONE) is None
