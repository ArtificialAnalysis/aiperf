# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-of-run checks on whether a run's results can be trusted.

Each check grades one figure of the run as ok, warn or fail against fixed limits.
A failed check makes the run an invalid submission; its results are still written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CreditPhase, RunCheckStatus
from aiperf.common.finite import is_finite_value
from aiperf.common.models.run_check_models import RunCheck
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    GaugeMetricData,
)
from aiperf.common.scenario.registry import get_scenario
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor

if TYPE_CHECKING:
    from aiperf.common.messages import MetricRecordsData
    from aiperf.common.models import DatasetMetadata, MetricResult
    from aiperf.common.models.loop_slice_times import LoopSliceTimes
    from aiperf.common.models.server_metrics_models import ServerMetricsResults
    from aiperf.config.resolution.plan import BenchmarkRun

LOOP_COMPRESSION_PCT = 80.0
THROUGHPUT_BIN_SECONDS = 300
THROUGHPUT_COLLAPSE_SHARE_OF_MEDIAN = 0.5

ACCEPTANCE_LENGTH_GAUGES = (
    "sglang:spec_accept_length",
    "trtllm_spec_decode_acceptance_length",
)


def grade_above(value: float, warn_above: float, fail_above: float) -> RunCheckStatus:
    """Fail above ``fail_above``, else warn above ``warn_above``."""
    if value > fail_above:
        return RunCheckStatus.FAIL
    if value > warn_above:
        return RunCheckStatus.WARN
    return RunCheckStatus.OK


def unavailable(name: str, limits: str, detail: str) -> RunCheck:
    """A check the run lacks the data for."""
    return RunCheck(
        name=name, status=RunCheckStatus.UNAVAILABLE, limits=limits, detail=detail
    )


@dataclass(slots=True)
class MeasuredReply:
    output_tokens: int
    max_tokens: int | None
    compression_pct: float | None
    """Share of the text zlib removes; set only for replies that reached max_tokens."""
    request_ns: int
    after_last_content_ns: int | None
    """Request time after the last content chunk; None when no chunk carried content."""

    @property
    def capped(self) -> bool:
        return self.max_tokens is not None and self.output_tokens >= self.max_tokens


class RunChecksAccumulator(BaseMetricsProcessor):
    """Keeps, for each profiling request, the few figures the run checks need.

    Records from every lane count toward the throughput check, since load stays at
    the user count while a lane replays past its slice; the other checks count
    measured requests only. Active only for scenarios whose spec sets ``run_checks``.
    """

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        super().__init__(run=run, **kwargs)
        scenario = run.cfg.scenario
        self.enabled = scenario is not None and get_scenario(scenario).run_checks
        self.recorded_tokens: dict[str, tuple[tuple[int | None, int | None], ...]] = {}
        self.measured_window_ns: tuple[int, int] | None = None

        self.requests = 0
        self.failed_requests = 0

        self.measured_starts_ns: list[int] = []
        self.replies: list[MeasuredReply] = []
        self.output_vs_recorded: list[tuple[int, int]] = []
        self.prompt_vs_recorded: list[tuple[int, int]] = []
        # (first token ns, end ns, output tokens) for every successful reply
        self.decode_spans: list[tuple[int, int, int]] = []

    def on_dataset_configured(self, metadata: DatasetMetadata) -> None:
        """Index each turn's recorded token counts by conversation."""
        self.recorded_tokens = {
            conversation.conversation_id: tuple(
                (None, None)
                if turn.recorded_tokens is None
                else (
                    turn.recorded_tokens.output_tokens,
                    turn.recorded_tokens.input_tokens,
                )
                for turn in conversation.turns
            )
            for conversation in metadata.conversations
            if any(turn.recorded_tokens is not None for turn in conversation.turns)
        }

    def set_loop_slice_times(self, times: LoopSliceTimes) -> None:
        self.measured_window_ns = times.measured_window_ns

    async def process_record(self, record: MetricRecordsData) -> None:
        metadata = record.metadata
        if not self.enabled or metadata.benchmark_phase != CreditPhase.PROFILING:
            return
        # A request cut off by the run's own stop is not a server failure.
        if metadata.was_cancelled:
            return
        self.requests += 1
        if not record.valid:
            self.failed_requests += 1
            return

        metrics = record.metrics
        output_tokens = metrics.get("output_sequence_length")
        ttft_ns = metrics.get("time_to_first_token")
        if output_tokens is not None and ttft_ns is not None:
            self.decode_spans.append(
                (
                    metadata.request_start_ns + int(ttft_ns),
                    metadata.request_end_ns,
                    int(output_tokens),
                )
            )
        if metadata.outside_slice or output_tokens is None:
            return

        self.measured_starts_ns.append(metadata.request_start_ns)
        request_ns = metadata.request_end_ns - metadata.request_start_ns
        latency_ns = metrics.get("request_latency")
        self.replies.append(
            MeasuredReply(
                output_tokens=int(output_tokens),
                max_tokens=metrics.get("requested_osl"),
                compression_pct=metrics.get("capped_reply_compression"),
                request_ns=request_ns,
                after_last_content_ns=None
                if latency_ns is None
                else max(0, request_ns - int(latency_ns)),
            )
        )

        turns = self.recorded_tokens.get(metadata.conversation_id or "")
        if turns is None or metadata.turn_index is None:
            return
        if not 0 <= metadata.turn_index < len(turns):
            return
        recorded_output, recorded_input = turns[metadata.turn_index]
        if recorded_output:
            # A recorded reply can exceed this turn's max_tokens.
            max_tokens = self.replies[-1].max_tokens
            if max_tokens is not None:
                recorded_output = min(recorded_output, max_tokens)
            self.output_vs_recorded.append((int(output_tokens), recorded_output))
        prompt_tokens = metrics.get("usage_prompt_tokens")
        if recorded_input and prompt_tokens is not None:
            self.prompt_vs_recorded.append((int(prompt_tokens), recorded_input))

    async def summarize(self, ctx: Any = None) -> list[MetricResult]:
        return []

    def run_checks(self, context_overflow_count: int) -> list[RunCheck] | None:
        """Grade the run. None when the scenario does not run checks."""
        if not self.enabled:
            return None
        return [
            self.check_output_vs_recorded(),
            *self.check_capped_replies(),
            self.check_looping_replies(),
            self.check_throughput_collapse(),
            self.check_time_after_last_content(),
            self.check_prompt_vs_recorded(),
            self.check_failed_requests(context_overflow_count),
        ]

    def check_output_vs_recorded(self) -> RunCheck:
        name = "output_vs_recorded"
        limits = "warn outside 0.85-1.15, fail outside 0.7-1.3"
        if not self.output_vs_recorded:
            return unavailable(name, limits, "The dataset records no reply lengths.")
        output, recorded = np.array(self.output_vs_recorded).sum(axis=0)
        ratio = float(output / recorded)
        if not 0.7 <= ratio <= 1.3:
            status = RunCheckStatus.FAIL
        elif not 0.85 <= ratio <= 1.15:
            status = RunCheckStatus.WARN
        else:
            status = RunCheckStatus.OK
        return RunCheck(
            name=name,
            status=status,
            value=ratio,
            limits=limits,
            detail=f"{ratio:.3f} x the recording: {output:,} output tokens against "
            f"{recorded:,} recorded, over {len(self.output_vs_recorded):,} measured "
            "replies.",
        )

    def check_capped_replies(self) -> tuple[RunCheck, RunCheck]:
        reply_name, token_name = "replies_at_cap", "output_in_capped_replies"
        reply_limits, token_limits = "warn > 0.5%, fail > 2%", "warn > 5%, fail > 10%"
        if not self.replies:
            return (
                unavailable(reply_name, reply_limits, "No measured replies."),
                unavailable(token_name, token_limits, "No measured replies."),
            )
        capped = [reply for reply in self.replies if reply.capped]
        reply_share = 100.0 * len(capped) / len(self.replies)
        capped_tokens = sum(reply.output_tokens for reply in capped)
        total_tokens = sum(reply.output_tokens for reply in self.replies)
        token_share = 100.0 * capped_tokens / total_tokens if total_tokens else 0.0
        return (
            RunCheck(
                name=reply_name,
                status=grade_above(reply_share, 0.5, 2.0),
                value=reply_share,
                limits=reply_limits,
                detail=f"{reply_share:.2f}%: {len(capped):,} of {len(self.replies):,} "
                "measured replies reached max_tokens.",
            ),
            RunCheck(
                name=token_name,
                status=grade_above(token_share, 5.0, 10.0),
                value=token_share,
                limits=token_limits,
                detail=f"{token_share:.1f}%: {capped_tokens:,} of {total_tokens:,} "
                "output tokens were in replies that reached max_tokens.",
            ),
        )

    def check_looping_replies(self) -> RunCheck:
        name = "looping_replies"
        limits = f"warn on any, fail > 0.5% of replies; a loop is a capped reply zlib shrinks by > {LOOP_COMPRESSION_PCT:.0f}%"
        if not self.replies:
            return unavailable(name, limits, "No measured replies.")
        loops = sum(
            1
            for reply in self.replies
            if reply.capped
            and reply.compression_pct is not None
            and reply.compression_pct > LOOP_COMPRESSION_PCT
        )
        share = 100.0 * loops / len(self.replies)
        if share > 0.5:
            status = RunCheckStatus.FAIL
        elif loops:
            status = RunCheckStatus.WARN
        else:
            status = RunCheckStatus.OK
        return RunCheck(
            name=name,
            status=status,
            value=share,
            limits=limits,
            detail=f"{share:.2f}%: {loops:,} of {len(self.replies):,} measured "
            "replies looped.",
        )

    def check_throughput_collapse(self) -> RunCheck:
        name = "throughput_collapse"
        limits = (
            "warn on any 5-minute bin under 50% of the median bin, fail on 3 or more"
        )
        if not self.measured_starts_ns:
            return unavailable(name, limits, "No measured replies.")
        # The window ends where measuring stopped, or below 16 users where the last
        # measured request went out; after that the load drains.
        start_ns, end_ns = self.measured_window_ns or (
            min(self.measured_starts_ns),
            max(self.measured_starts_ns),
        )
        bin_ns = THROUGHPUT_BIN_SECONDS * NANOS_PER_SECOND
        bin_count = (end_ns - start_ns) // bin_ns
        if bin_count < 2:
            return unavailable(
                name, limits, "Measuring lasted under two 5-minute bins."
            )
        # Each reply's output tokens are spread evenly from its first token to its end.
        edges = start_ns + bin_ns * np.arange(bin_count + 1, dtype=np.float64)
        spans = np.array(self.decode_spans, dtype=np.float64).reshape(-1, 3)
        first_ns, last_ns, output_tokens = spans[spans[:, 1] > spans[:, 0]].T
        overlap_ns = np.clip(
            np.minimum(edges[1:], last_ns[:, None])
            - np.maximum(edges[:-1], first_ns[:, None]),
            0,
            None,
        )
        tokens = (overlap_ns * (output_tokens / (last_ns - first_ns))[:, None]).sum(
            axis=0
        )
        median = float(np.median(tokens))
        low_bins = int((tokens < THROUGHPUT_COLLAPSE_SHARE_OF_MEDIAN * median).sum())
        if low_bins >= 3:
            status = RunCheckStatus.FAIL
        elif low_bins:
            status = RunCheckStatus.WARN
        else:
            status = RunCheckStatus.OK
        return RunCheck(
            name=name,
            status=status,
            value=float(low_bins),
            limits=limits,
            detail=f"{low_bins} of {bin_count} bins under half the median of "
            f"{median / THROUGHPUT_BIN_SECONDS:,.0f} output tokens/s.",
        )

    def check_time_after_last_content(self) -> RunCheck:
        name = "time_after_last_content"
        limits = "warn > 2%, fail > 10% of request time"
        timed = [
            (reply.request_ns, reply.after_last_content_ns)
            for reply in self.replies
            if reply.after_last_content_ns is not None
        ]
        if not timed:
            return unavailable(name, limits, "No measured replies with content.")
        request_ns, tail_ns = np.array(timed, dtype=np.float64).sum(axis=0)
        share = 100.0 * float(tail_ns / request_ns) if request_ns else 0.0
        return RunCheck(
            name=name,
            status=grade_above(share, 2.0, 10.0),
            value=share,
            limits=limits,
            detail=f"{share:.2f}%: {tail_ns / NANOS_PER_SECOND:,.1f} s of "
            f"{request_ns / NANOS_PER_SECOND:,.1f} s of measured request time came "
            "after the last content chunk.",
        )

    def check_prompt_vs_recorded(self) -> RunCheck:
        name = "prompt_vs_recorded"
        limits = "warn beyond 3%, fail beyond 10% either way"
        if not self.prompt_vs_recorded:
            return unavailable(
                name,
                limits,
                "The dataset records no prompt lengths, or the server reports no usage.",
            )
        served, recorded = np.array(self.prompt_vs_recorded).sum(axis=0)
        difference = 100.0 * float(served / recorded - 1.0)
        return RunCheck(
            name=name,
            status=grade_above(abs(difference), 3.0, 10.0),
            value=difference,
            limits=limits,
            detail=f"{difference:+.1f}%: the server counted {served:,} prompt tokens "
            f"against {recorded:,} recorded, over {len(self.prompt_vs_recorded):,} "
            "measured requests.",
        )

    def check_failed_requests(self, context_overflow_count: int) -> RunCheck:
        name = "failed_requests"
        limits = "warn > 0.5%, fail > 1%"
        total = self.requests + context_overflow_count
        if not total:
            return unavailable(name, limits, "No requests.")
        failed = self.failed_requests + context_overflow_count
        share = 100.0 * failed / total
        return RunCheck(
            name=name,
            status=grade_above(share, 0.5, 1.0),
            value=share,
            limits=limits,
            detail=f"{share:.2f}%: {failed:,} of {total:,} requests failed, "
            f"{context_overflow_count:,} of them on context overflow.",
        )


def check_acceptance_length(
    server_metrics_results: ServerMetricsResults | None,
    pooled_acceptance_histogram: dict[int, int] | None,
) -> RunCheck:
    """Warn when neither the server's metrics nor its replies give an acceptance length."""
    name = "acceptance_length"
    limits = "warn when missing"
    found: list[tuple[float, str]] = []
    steps = sum((pooled_acceptance_histogram or {}).values())
    if steps:
        found.append(
            (
                sum((j + 1) * n for j, n in pooled_acceptance_histogram.items())
                / steps,
                "per-request stats",
            )
        )
    summaries = (
        server_metrics_results.endpoint_summaries
        if server_metrics_results is not None
        else None
    ) or {}
    for summary in summaries.values():
        for metric_name in ACCEPTANCE_LENGTH_GAUGES:
            metric = summary.metrics.get(metric_name)
            if not isinstance(metric, GaugeMetricData):
                continue
            averages = [
                series.stats.avg
                for series in metric.series
                if series.stats is not None
                and is_finite_value(series.stats.avg)
                and series.stats.avg > 0
            ]
            if averages:
                found.append((sum(averages) / len(averages), metric_name))
        accepted = summary.metrics.get("vllm:spec_decode_num_accepted_tokens")
        drafts = summary.metrics.get("vllm:spec_decode_num_drafts")
        if isinstance(accepted, CounterMetricData) and isinstance(
            drafts, CounterMetricData
        ):
            accepted_total = sum(s.stats.total or 0 for s in accepted.series if s.stats)
            draft_total = sum(s.stats.total or 0 for s in drafts.series if s.stats)
            if draft_total:
                found.append(
                    (1.0 + accepted_total / draft_total, "vllm:spec_decode counters")
                )
    if not found:
        return RunCheck(
            name=name,
            status=RunCheckStatus.WARN,
            limits=limits,
            detail="Neither the server's metrics nor its replies gave a "
            "speculative-decoding acceptance length.",
        )
    length, source = found[0]
    return RunCheck(
        name=name,
        status=RunCheckStatus.OK,
        value=length,
        limits=limits,
        detail=f"{length:.2f} tokens per verify step, from {source}, over the whole "
        "profiling phase.",
    )
