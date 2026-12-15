# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-of-run checks on whether a run's results can be trusted.

A failed check makes the run an invalid submission; its results are still written.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CreditPhase, RunCheckStatus
from aiperf.common.exceptions import PostProcessorDisabled
from aiperf.common.finite import is_finite_value
from aiperf.common.models.record_models import reply_capped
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
from aiperf.common.server_reports import is_engine_metric
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor

if TYPE_CHECKING:
    from aiperf.common.messages import MetricRecordsData
    from aiperf.common.models import MetricResult
    from aiperf.common.models.server_metrics_models import (
        ServerMetricsEndpointSummary,
        ServerMetricsResults,
    )
    from aiperf.config.resolution.plan import BenchmarkRun


class RunChecksAccumulator(BaseMetricsProcessor):
    """Gathers, over measured replies, what explains a failed check: reply lengths against the recording, and where
    capped replies were cut off. The checks themselves are graded from the per-request file (see loop_grading)."""

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        scenario = run.cfg.scenario
        if scenario is None or not get_scenario(scenario).run_checks:
            raise PostProcessorDisabled("The scenario runs no checks.")
        super().__init__(run=run, **kwargs)
        self.totals: Counter[str] = Counter()
        # (replay, recorded) output tokens for measured replies with a recorded reply
        self.length_pairs: list[tuple[float, float]] = []
        self.capped_cut_off_in: Counter[CutOffIn] = Counter()

    async def process_record(self, record: MetricRecordsData) -> None:
        metadata, metrics, totals = record.metadata, record.metrics, self.totals
        if (
            metadata.benchmark_phase != CreditPhase.PROFILING
            or metadata.was_cancelled
            or not record.valid
            or metadata.outside_slice
        ):
            return
        output_tokens = metrics.get("output_sequence_length")
        if output_tokens is None:
            return
        max_tokens = metadata.reply_end.max_tokens
        recorded = metadata.recorded_tokens
        recorded_output = recorded and recorded.output
        if reply_capped(output_tokens, max_tokens, metadata.reply_end.finish_reason):
            totals["capped_replies"] += 1
            totals["capped_where_recording_reached_cap"] += (
                max_tokens is not None and (recorded_output or 0) >= max_tokens
            )
            if record.capped_reply is not None:
                self.capped_cut_off_in[record.capped_reply.cut_off_in] += 1
        if recorded_output:
            self.length_pairs.append((output_tokens, recorded_output))

    async def summarize(self, ctx: Any = None) -> list[MetricResult]:
        return []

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


_NOT_COLLECTED = "No server metrics were collected"
_UNREACHABLE = "were unreachable"
_NOT_THE_ENGINES = "gave none of the serving engine's own metrics while the run went"
_STOPPED = "stopped answering"
METRICS_SILENT_S = 60
"""How long before a run's end the engine's metrics may last have been read. Servers in good order: a second or two."""
_UNANSWERED = "gave no metrics"
DECLARED = "Declared with --server-cannot-report."
ACCEPTANCE_LENGTH_LIMITS = "flag when the server's metrics were not read"


def check_acceptance_length(
    server_metrics_results: ServerMetricsResults | None,
    per_request_length: float | None,
    *,
    endpoints_configured: list[str],
    endpoints_reachable: list[str],
    unanswered: Sequence[str] = (),
    declared: bool = False,
) -> RunCheck:
    """The acceptance length the server's metrics or its replies give; no flag when they give none.

    A server with no speculative decoding has none to report, so metrics that were read and hold none are no flag:
    the submission says whether it uses speculative decoding. Metrics that could not be read, that stopped
    answering, that are a router's or a front end's, or that one of several servers did not give, are a flag:
    nothing in the run then shows whether the server does.
    """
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
    if found:
        detail = f"{length:.2f} tokens per verify step, from {source}, over the whole profiling phase."
    else:
        detail = _why_no_acceptance_length(endpoints_configured, endpoints_reachable, _engine_endpoints(server_metrics_results), unanswered)  # fmt: skip
        detail += f" {DECLARED}" if declared else ""
        detail += " A server that uses speculative decoding should report one."
    # A length that came with the replies covers the run whatever became of the metrics.
    if not per_request_length:
        detail += _stopped_answering(server_metrics_results)
    return RunCheck(
        name="acceptance_length",
        status=status_of_acceptance_length(detail, given=bool(found)),
        value=length,
        limits=ACCEPTANCE_LENGTH_LIMITS,
        detail=detail,
    )


def _engine_endpoints(
    results: ServerMetricsResults | None,
) -> list[ServerMetricsEndpointSummary]:
    """The endpoints that gave a serving engine's own metrics during the run."""
    summaries = (results and results.endpoint_summaries) or {}
    return [s for s in summaries.values() if any(map(is_engine_metric, s.metrics))]


def _stopped_answering(results: ServerMetricsResults | None) -> str:
    """What to say of engine metrics that were read and then stopped, well before the run ended; nothing otherwise."""
    silent_s = [(results.end_ns - s.info.last_fetch_ns) / NANOS_PER_SECOND for s in _engine_endpoints(results)]  # fmt: skip
    if max(silent_s, default=0) <= METRICS_SILENT_S:
        return ""
    return f" The engine's metrics {_STOPPED} {max(silent_s):,.0f} s before the run ended: nothing after that is in them."


def _why_no_acceptance_length(
    configured: list[str],
    reachable: list[str],
    engines_own: list[ServerMetricsEndpointSummary],
    unanswered: Sequence[str],
) -> str:
    """What to say of a run that gives none: which metrics were read, and whose they were."""
    if not configured:
        return f"{_NOT_COLLECTED}, and no reply carried an acceptance length."
    if not reachable:
        urls = ", ".join(redact_url(url) for url in configured)
        return f"Server metrics at {urls} {_UNREACHABLE}, and no reply carried an acceptance length."
    if unanswered:
        return f"Server metrics at {', '.join(unanswered)} {_UNANSWERED}, and no reply carried an acceptance length."
    urls = ", ".join(redact_url(url) for url in reachable)
    if not engines_own:
        return f"Server metrics from {urls} {_NOT_THE_ENGINES}, and no reply carried an acceptance length."
    return f"Server metrics from {urls} had no acceptance-length series, and no reply carried one."


def status_of_acceptance_length(detail: str, *, given: bool) -> RunCheckStatus:
    """The status of the check, from its detail, which is all a saved run keeps of why it gives no length."""
    unread = any(why in detail for why in (_UNREACHABLE, _NOT_COLLECTED, _NOT_THE_ENGINES, _UNANSWERED, _STOPPED))  # fmt: skip
    if unread:
        return RunCheckStatus.NOT_REPORTED
    return RunCheckStatus.OK if given else RunCheckStatus.NOT_APPLICABLE
