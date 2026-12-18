# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a scenario needs a server to report, and what a server may declare that it cannot."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Literal

ServerReport = Literal["metrics", "prompt_tokens", "finish_reasons", "power"]

ENGINE_METRICS = ("vllm:cache_config_info", "vllm:generation_tokens", "sglang:", "trtllm_")  # fmt: skip
"""How the names of a serving engine's own metrics start. For vLLM two that its router, whose metrics are also named
``vllm:``, does not give."""


def is_engine_metric(name: str) -> bool:
    """Whether a metric of this name comes from a serving engine itself, not from a router or a front end."""
    return name.startswith(ENGINE_METRICS)


def holds_engine_metrics(page: str) -> bool:
    """Whether a Prometheus page is a serving engine's own. A type line counts: an engine that has served nothing yet
    may name a metric and give no value."""
    return any(
        is_engine_metric(line.removeprefix("# TYPE ")) for line in page.splitlines()
    )


def why_metrics_cannot_be_used(
    *, engine_metrics_found: bool, unanswered: list[str]
) -> str | None:
    """Why the engine's own metrics cannot be read, in words for the user; None when they can.

    ``unanswered`` are the addresses that had to answer and did not: those given with --server-metrics, or, with none
    given, each inference URL's own.
    """
    if unanswered:
        return f"{', '.join(unanswered)} gave no metrics"
    if not engine_metrics_found:
        return (
            "no address gave a metric of the engine itself (vLLM, SGLang or TensorRT-LLM); a router or a front end "
            "such as Dynamo answers with its own"
        )
    return None


def why_power_cannot_be_used(
    *,
    gave_power: Collection[str],
    serving: Collection[str],
    too_few_readings: Collection[str] = (),
    unanswered: Collection[str] = (),
) -> str | None:
    """Why the power of the GPUs that serve the model cannot be read, in words for the user; None when it can.

    ``gave_power`` are the UUIDs of the GPUs that gave a reading, and ``serving`` those named with --serving-gpus.
    ``too_few_readings`` gave some, and not enough before the start to show their idle power. ``unanswered`` are the
    addresses given with --gpu-telemetry that did not answer: with no GPUs named, theirs could never be named later.
    """
    if not gave_power:
        return "no GPU gave a power reading"
    if unanswered and not serving:
        return f"{', '.join(unanswered)} gave no GPU readings"
    if not serving and all(uuid in too_few_readings for uuid in gave_power):
        return (
            "no GPU gave enough power readings before the start to show its idle power"
        )
    missing = [uuid for uuid in serving if uuid not in gave_power]
    if missing:
        return (
            f"{len(missing)} of the {len(serving)} GPUs in --serving-gpus gave no power reading: "
            f"{', '.join(missing)}"
        )
    thin = [uuid for uuid in serving if uuid in too_few_readings]
    if thin:
        return (
            f"{len(thin)} of the {len(serving)} GPUs in --serving-gpus gave too few power readings before the start "
            f"to show their idle power: {', '.join(thin)}"
        )
    return None


DECLARED = "Declared with --server-cannot-report."
"""What a check's detail says when it has nothing to grade because of a declaration."""

HOW_TO_GIVE_METRICS = (
    "Start SGLang with --enable-metrics. Behind a router or Dynamo, pass --server-metrics with the address of every "
    "server or worker, not the front end's."
)


HOW_TO_GIVE_POWER = (
    "Run a GPU exporter on every node that serves the model, and pass the address of each: --gpu-telemetry "
    "http://<node>:9400/metrics."
)


def how_to_declare(report: ServerReport, declared: Iterable[ServerReport]) -> str:
    """The option that declares one more thing the server cannot report. It names what the run declared already, as the
    option given again would replace that."""
    return f"pass --server-cannot-report {' '.join([*declared, report])}, and say why in the submission"
