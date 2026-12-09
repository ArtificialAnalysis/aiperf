# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from aiperf.common.models import RequestInfo
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.endpoints.openai_completions import CompletionsEndpoint

RENDERED_FIELDS = frozenset(
    {
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "reasoning_effort",
        "chat_template_kwargs",
        "max_completion_tokens",
    }
)


class RenderedChatEndpoint(CompletionsEndpoint):
    """Chat requests sent as token ids: ``/v1/tokenize`` renders each with the server's chat template, then
    ``/v1/completions`` generates. For fixed replay on SGLang, whose chat endpoint ends a reply at a tool call
    even with ``ignore_eos``.
    """

    render_path = "/v1/tokenize"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.chat = ChatEndpoint(*args, **kwargs)

    def format_payload(self, request_info: RequestInfo) -> dict[str, Any]:
        """The chat request, which ``/v1/tokenize`` renders."""
        return self.chat.format_payload(request_info)

    def completion_payload(
        self, chat_payload: dict[str, Any], prompt_ids: list[int]
    ) -> dict[str, Any]:
        """The ``/v1/completions`` request for the rendered ids, with the chat request's sampling settings."""
        payload = {k: v for k, v in chat_payload.items() if k not in RENDERED_FIELDS}
        payload["prompt"] = prompt_ids
        max_tokens = chat_payload.get("max_completion_tokens")
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload
