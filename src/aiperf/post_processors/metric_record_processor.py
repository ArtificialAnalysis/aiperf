# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aiperf.common.enums import MetricType
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.messages import MetricRecordsData
from aiperf.common.models import (
    ParsedResponseRecord,
    ReasoningResponseData,
    ToolCallResponseData,
)
from aiperf.common.models.record_models import MetricRecordMetadata, reply_capped
from aiperf.common.models.run_check_models import CappedReply
from aiperf.common.scenario.registry import get_scenario
from aiperf.common.types import MetricTagT
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

CAPPED_REPLY_TAIL_CHARS = 2000


class MetricRecordProcessor(BaseMetricsProcessor):
    """Processor for metric records.

    This is the first stage of the metrics processing pipeline, and is done is a distributed manner across multiple service instances.
    It is responsible for streaming the records to the post processor, and computing the metrics from the records.
    It computes metrics from MetricType.RECORD and MetricType.AGGREGATE types."""

    def __init__(
        self,
        run: BenchmarkRun,
        **kwargs,
    ) -> None:
        super().__init__(run=run, **kwargs)
        scenario = run.cfg.scenario
        self.keep_capped_replies = (
            scenario is not None and get_scenario(scenario).record_capped_replies
        )

        # Store a reference to the parse_record function for valid metrics.
        # This is done to avoid extra attribute lookups.
        self.valid_parse_funcs: list[
            tuple[MetricTagT, Callable[[ParsedResponseRecord, MetricRecordDict], Any]]
        ] = [
            (metric.tag, metric.parse_record)  # type: ignore
            for metric in self._setup_metrics(
                MetricType.RECORD, MetricType.AGGREGATE, exclude_error_metrics=True
            )
        ]

        # Store a reference to the parse_record function for error metrics.
        # This is done to avoid extra attribute lookups.
        self.error_parse_funcs: list[
            tuple[MetricTagT, Callable[[ParsedResponseRecord, MetricRecordDict], Any]]
        ] = [
            (metric.tag, metric.parse_record)  # type: ignore
            for metric in self._setup_metrics(
                MetricType.RECORD, MetricType.AGGREGATE, error_metrics_only=True
            )
        ]

    def _capped_reply(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
        metadata: MetricRecordMetadata,
    ) -> CappedReply | None:
        """What a reply that reached its cap was writing; None for any other reply."""
        output_tokens = record_metrics.get("output_sequence_length")
        if (
            not self.keep_capped_replies
            or output_tokens is None
            or not reply_capped(
                output_tokens,
                metadata.reply_end.max_tokens,
                metadata.reply_end.finish_reason,
            )
        ):
            return None
        last_data = next(
            (r.data for r in reversed(record.responses) if r.data is not None),
            None,
        )
        if isinstance(last_data, ToolCallResponseData):
            cut_off_in = "tool_call"
        elif isinstance(last_data, ReasoningResponseData) and not last_data.content:
            cut_off_in = "reasoning"
        else:
            cut_off_in = "answer"
        text = "".join(
            r.data.get_text() for r in record.responses if r.data is not None
        )
        return CappedReply(
            cut_off_in=cut_off_in,
            compression_pct=record_metrics.get("capped_reply_compression"),
            text_tail=text[-CAPPED_REPLY_TAIL_CHARS:],
        )

    async def process_record(
        self, record: ParsedResponseRecord, metadata: MetricRecordMetadata
    ) -> MetricRecordsData:
        """Process a response record from the inference results parser.

        Emits a finished ``MetricRecordsData`` (the ``metric_records`` typed
        channel record) carrying the computed metrics plus the trace_data and
        error captured off the record, so it ships generically alongside every
        other producer's typed record.
        """
        record_metrics: MetricRecordDict = MetricRecordDict()
        parse_funcs = self.valid_parse_funcs if record.valid else self.error_parse_funcs
        # NOTE: Need to parse the record in a loop, as the parse_record function may depend on the results of previous metrics.
        for tag, parse_func in parse_funcs:
            try:
                record_metrics[tag] = parse_func(record, record_metrics)
            except NoMetricValue as e:
                self.trace(
                    lambda tag=tag, e=e: f"No metric value for metric '{tag}': {e!r}"
                )
            except Exception as e:
                self.warning(f"Error parsing record for metric '{tag}': {e!r}")

        # Keep what a reply that reached max_tokens was writing, for the capped replies export.
        capped_reply = None
        try:
            capped_reply = self._capped_reply(record, record_metrics, metadata)
        except Exception as e:  # noqa: BLE001 - this is extra: the request's row must still be written
            self.warning(f"Could not keep what a capped reply was writing: {e!r}")

        return MetricRecordsData(
            metadata=metadata,
            metrics=record_metrics,
            trace_data=record.request.trace_data,
            spec_decode_acceptance=record.spec_decode_acceptance,
            error=record.request.error,
            capped_reply=capped_reply,
        )
