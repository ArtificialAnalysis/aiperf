# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a scenario needs a server to report, and what a server may declare that it cannot."""

from __future__ import annotations

from typing import Literal

ServerReport = Literal["metrics", "cached_tokens", "reasoning_tokens", "prompt_tokens", "finish_reasons"]  # fmt: skip

ENGINE_SERIES_PREFIXES = ("vllm:", "sglang:", "trtllm_")
"""How the series of a serving engine's own metrics start. A router's or a front end's page has none of them."""


def holds_engine_series(metrics_page: str) -> bool:
    """Whether a Prometheus page gives at least one series of a serving engine itself."""
    return any(
        line.startswith(ENGINE_SERIES_PREFIXES) for line in metrics_page.splitlines()
    )


def why_metrics_cannot_be_used(
    *, collected: bool, engine_series_found: bool, given_unreachable: list[str]
) -> str | None:
    """Why the engine's own metrics cannot be read, in words for the user; None when they can.

    ``given_unreachable`` are the addresses the user gave with --server-metrics that did not answer. The inference
    URL's own address may lack them without harm: behind a router it always does.
    """
    if not collected:
        return "server metrics are switched off (--no-server-metrics)"
    if given_unreachable:
        return f"{', '.join(given_unreachable)} did not answer"
    if not engine_series_found:
        return (
            "no address gave a metric of the serving engine itself (vLLM, SGLang or TensorRT-LLM); a router or a "
            "front end such as Dynamo answers with its own"
        )
    return None
