# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-of-run checks on whether a run's results can be trusted.

A failed check makes the run an invalid submission; its results are still written.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from aiperf.analysis.sweepline import throughput_sweep_line
from aiperf.analysis.sweepline_stats import compute_time_weighted_stats
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CreditPhase, RunCheckStatus
from aiperf.common.exceptions import PostProcessorDisabled
from aiperf.common.finite import is_finite_value
from aiperf.common.models.run_check_models import (
    CutOffIn,
    LengthSummary,
    RunCheck,
    RunDiagnostics,
)
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    GaugeMetricData,
)
from aiperf.common.redact import redact_url
from aiperf.common.scenario.registry import get_scenario
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor

if TYPE_CHECKING:
    from aiperf.common.messages import MetricRecordsData
    from aiperf.common.models import MetricResult
    from aiperf.common.models.loop_slice_times import LoopSliceTimes
    from aiperf.common.models.server_metrics_models import ServerMetricsResults
    from aiperf.config.resolution.plan import BenchmarkRun


def grade(
    name: str,
    value: float | None,
    *,
    warn: float,
    fail: float,
    unit: str,
    detail: str,
) -> RunCheck:
    """Fail when |value| is above fail, warn above warn; unavailable when None."""
    if value is None:
        status = RunCheckStatus.UNAVAILABLE
    elif abs(value) > fail:
        status = RunCheckStatus.FAIL
    elif abs(value) > warn:
        status = RunCheckStatus.WARN
    else:
        status = RunCheckStatus.OK
    return RunCheck(
        name=name,
        status=status,
        value=value,
        limits=f"warn > {warn:g}{unit}, fail > {fail:g}{unit}",
        detail=detail,
    )


class RunChecksAccumulator(BaseMetricsProcessor):
    """Sums, over profiling requests, the figures the run checks grade.

    Throughput counts every lane's replies, since load stays at the user count while
    a lane replays past its slice; the other checks count measured replies only.
    """

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        scenario = run.cfg.scenario
        if scenario is None or not get_scenario(scenario).run_checks:
            raise PostProcessorDisabled("The scenario runs no checks.")
        super().__init__(run=run, **kwargs)
        self.measured_window_ns: tuple[int, int] | None = None
        self.totals: Counter[str] = Counter()
        self.measured_starts_ns: list[int] = []
        # (first token ns, end ns, output tokens) for every successful reply
        self.decode_spans: list[tuple[float, float, float]] = []
        # (replay, recorded) output tokens for measured replies with a recorded reply
        self.length_pairs: list[tuple[float, float]] = []
        self.capped_cut_off_in: Counter[CutOffIn] = Counter()

    def set_loop_slice_times(self, times: LoopSliceTimes) -> None:
        self.measured_window_ns = times.measured_window_ns

    async def process_record(self, record: MetricRecordsData) -> None:
        metadata, metrics, totals = record.metadata, record.metrics, self.totals
        # A request cut off by the run's own stop is not a server failure.
        if metadata.benchmark_phase != CreditPhase.PROFILING or metadata.was_cancelled:
            return
        totals["requests"] += 1
        if not record.valid:
            totals["failed_requests"] += 1
            return
        output_tokens = metrics.get("output_sequence_length")
        ttft_ns = metrics.get("time_to_first_token")
        if output_tokens is not None and ttft_ns is not None:
            self.decode_spans.append(
                (
                    metadata.request_start_ns + ttft_ns,
                    metadata.request_end_ns,
                    output_tokens,
                )
            )
        if metadata.outside_slice or output_tokens is None:
            return

        self.measured_starts_ns.append(metadata.request_start_ns)
        totals["replies"] += 1
        totals["output_tokens"] += output_tokens
        max_tokens = metadata.reply_end.max_tokens
        recorded = metadata.recorded_tokens
        recorded_output = recorded and recorded.output
        if max_tokens is not None and output_tokens >= max_tokens:
            totals["capped_replies"] += 1
            totals["capped_tokens"] += output_tokens
            totals["looping_replies"] += metrics.get("capped_reply_compression", 0) > 80
            totals["capped_where_recording_reached_cap"] += (
                recorded_output or 0
            ) >= max_tokens
            if record.capped_reply is not None:
                self.capped_cut_off_in[record.capped_reply.cut_off_in] += 1
        latency_ns = metrics.get("request_latency")
        if latency_ns is not None:
            request_ns = metadata.request_end_ns - metadata.request_start_ns
            totals["request_ns"] += request_ns
            totals["after_last_content_ns"] += max(0, request_ns - latency_ns)

        if recorded_output:
            totals["compared_output_tokens"] += output_tokens
            # A recorded reply can exceed this turn's max_tokens.
            totals["recorded_output_tokens"] += min(
                recorded_output, max_tokens or recorded_output
            )
            self.length_pairs.append((output_tokens, recorded_output))
        prompt_tokens = metrics.get("usage_prompt_tokens")
        recorded_input = recorded and recorded.input
        if recorded_input and prompt_tokens is not None:
            totals["served_prompt_tokens"] += prompt_tokens
            totals["recorded_prompt_tokens"] += recorded_input

    async def summarize(self, ctx: Any = None) -> list[MetricResult]:
        return []

    def run_checks(self, context_overflow_count: int) -> list[RunCheck]:
        totals = self.totals

        # Count 5-minute bins of output throughput under half the median bin; below
        # 16 users the window ends at the last measured request.
        start_ns, end_ns = self.measured_window_ns or (
            min(self.measured_starts_ns, default=0),
            max(self.measured_starts_ns, default=0),
        )
        bin_ns = 300 * NANOS_PER_SECOND
        bin_count = int((end_ns - start_ns) // bin_ns)
        low_bins, throughput_detail = None, "Measuring lasted under two 5-minute bins."
        if bin_count >= 2:
            spans = np.array(self.decode_spans, dtype=np.float64).reshape(-1, 3)
            times, rates = throughput_sweep_line(*spans.T)
            bin_rates = np.array(
                [
                    compute_time_weighted_stats(
                        times, rates, start_ns + i * bin_ns, start_ns + (i + 1) * bin_ns
                    ).avg
                    for i in range(bin_count)
                ]
            )
            median = float(np.median(bin_rates))
            low_bins = int((bin_rates < 0.5 * median).sum())
            throughput_detail = (
                f"{low_bins} of {bin_count} bins under half the median of "
                f"{median * NANOS_PER_SECOND:,.0f} output tokens/s."
            )

        replies, capped = totals["replies"], totals["capped_replies"]
        recording_capped = totals["capped_where_recording_reached_cap"]
        output, capped_output = totals["output_tokens"], totals["capped_tokens"]
        loops = totals["looping_replies"]
        served_output = totals["compared_output_tokens"]
        recorded_output = totals["recorded_output_tokens"]
        served_prompt = totals["served_prompt_tokens"]
        recorded_prompt = totals["recorded_prompt_tokens"]
        request_s = totals["request_ns"] / NANOS_PER_SECOND
        tail_s = totals["after_last_content_ns"] / NANOS_PER_SECOND
        failed = totals["failed_requests"] + context_overflow_count
        requests = totals["requests"] + context_overflow_count
        # fmt: off
        shares = [  # (name, part, whole, warn %, fail %, detail)
            ("output_vs_recorded", served_output - recorded_output, recorded_output, 15, 30, f"{served_output:,.0f} output tokens against {recorded_output:,.0f} recorded."),
            ("replies_at_cap", capped, replies, 0.5, 2, f"{capped:,.0f} of {replies:,.0f} measured replies reached max_tokens; the recording reached it on {recording_capped:,.0f} of those turns."),
            ("output_in_capped_replies", capped_output, output, 5, 10, f"{capped_output:,.0f} of {output:,.0f} output tokens were in capped replies."),
            ("looping_replies", loops, replies, 0, 0.5, f"{loops:,.0f} of {replies:,.0f} measured replies looped."),
            ("time_after_last_content", tail_s, request_s, 2, 10, f"{tail_s:,.1f} s of {request_s:,.1f} s came after the last content chunk."),
            ("prompt_vs_recorded", served_prompt - recorded_prompt, recorded_prompt, 3, 10, f"{served_prompt:,.0f} prompt tokens against {recorded_prompt:,.0f} recorded."),
            ("failed_requests", failed, requests, 0.5, 1, f"{failed:,.0f} of {requests:,.0f} requests failed, {context_overflow_count:,.0f} on context overflow."),
        ]
        # fmt: on
        checks = [
            grade(
                name,
                100 * part / whole if whole else None,
                warn=warn,
                fail=fail,
                unit="%",
                detail=detail,
            )
            for name, part, whole, warn, fail, detail in shares
        ]
        throughput_check = grade(
            "throughput_collapse",
            low_bins,
            warn=0,
            fail=2,
            unit=" bins",
            detail=throughput_detail,
        )
        checks.insert(4, throughput_check)
        return checks

    def run_diagnostics(self) -> RunDiagnostics:
        lengths = np.array(self.length_pairs, dtype=np.float64).reshape(-1, 2)
        compared = len(lengths)
        return RunDiagnostics(
            replies_compared=compared,
            replay_lengths=summarize_lengths(lengths[:, 0]) if compared else None,
            recorded_lengths=summarize_lengths(lengths[:, 1]) if compared else None,
            capped_replies=self.totals["capped_replies"],
            capped_where_recording_reached_cap=self.totals[
                "capped_where_recording_reached_cap"
            ],
            capped_cut_off_in=dict(self.capped_cut_off_in),
        )


def summarize_lengths(lengths: np.ndarray) -> LengthSummary:
    """Percentiles of reply lengths and the shares of long replies."""
    p50, p90, p99 = np.percentile(lengths, [50, 90, 99])
    return LengthSummary(
        p50=float(p50),
        p90=float(p90),
        p99=float(p99),
        share_at_least_2048_pct=100 * float(np.mean(lengths >= 2048)),
        share_at_least_4096_pct=100 * float(np.mean(lengths >= 4096)),
    )


def check_acceptance_length(
    server_metrics_results: ServerMetricsResults | None,
    per_request_length: float | None,
    *,
    endpoints_configured: list[str],
    endpoints_reachable: list[str],
) -> RunCheck:
    """Warn when neither the server's metrics nor its replies give an acceptance length."""
    found = [(per_request_length, "per-request stats")] if per_request_length else []
    summaries = server_metrics_results and server_metrics_results.endpoint_summaries
    for summary in (summaries or {}).values():
        for name in (
            "sglang:spec_accept_length",
            "trtllm_spec_decode_acceptance_length",
        ):
            metric = summary.metrics.get(name)
            if isinstance(metric, GaugeMetricData):
                averages = [
                    s.stats.avg
                    for s in metric.series
                    if s.stats and is_finite_value(s.stats.avg) and s.stats.avg > 0
                ]
                if averages:
                    found.append((sum(averages) / len(averages), name))
        accepted = summary.metrics.get("vllm:spec_decode_num_accepted_tokens")
        drafts = summary.metrics.get("vllm:spec_decode_num_drafts")
        if isinstance(accepted, CounterMetricData) and isinstance(
            drafts, CounterMetricData
        ):
            draft_total = sum(s.stats.total or 0 for s in drafts.series if s.stats)
            if draft_total:
                accepted_total = sum(
                    s.stats.total or 0 for s in accepted.series if s.stats
                )
                found.append(
                    (1.0 + accepted_total / draft_total, "vllm:spec_decode counters")
                )
    length, source = found[0] if found else (None, "")
    configured = ", ".join(redact_url(url) for url in endpoints_configured)
    reachable = ", ".join(redact_url(url) for url in endpoints_reachable)
    if found:
        detail = (
            f"{length:.2f} tokens per verify step, from {source}, over the whole "
            "profiling phase."
        )
    elif not endpoints_configured:
        detail = "No server metrics were collected, and no reply carried an acceptance length."
    elif not endpoints_reachable:
        detail = f"Server metrics at {configured} were unreachable, and no reply carried an acceptance length."
    else:
        detail = f"Server metrics from {reachable} had no acceptance-length series, and no reply carried one."
    return RunCheck(
        name="acceptance_length",
        status=RunCheckStatus.OK if found else RunCheckStatus.WARN,
        value=length,
        limits="warn when missing",
        detail=detail,
    )
