# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aiperf.common.environment import Environment
from aiperf.common.exceptions import PostProcessorDisabled
from aiperf.common.mixins import BufferedJSONLWriterMixin
from aiperf.common.models.record_models import MetricResult
from aiperf.common.models.run_check_models import CappedReplyRow
from aiperf.common.scenario.registry import get_scenario
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor

if TYPE_CHECKING:
    from aiperf.common.messages import MetricRecordsData
    from aiperf.config.resolution.plan import BenchmarkRun


class CappedRepliesJSONLWriter(
    BaseMetricsProcessor, BufferedJSONLWriterMixin[CappedReplyRow]
):
    """Writes each reply that reached max_tokens, with the end of its text, to JSONL.

    Registered as a ``stream_exporter``. Self-disables unless the scenario records capped replies.
    """

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        scenario = run.cfg.scenario
        if scenario is None or not get_scenario(scenario).record_capped_replies:
            raise PostProcessorDisabled("The scenario records no capped replies.")
        output_file = run.cfg.artifacts.capped_replies_jsonl_file
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.unlink(missing_ok=True)
        super().__init__(
            run=run,
            output_file=output_file,
            batch_size=Environment.RECORD.EXPORT_BATCH_SIZE,
            **kwargs,
        )
        self.info(f"Capped replies export enabled: {self.output_file}")

    async def process_record(self, record_data: MetricRecordsData) -> None:
        capped_reply = record_data.capped_reply
        if capped_reply is None:
            return
        metadata, metrics = record_data.metadata, record_data.metrics
        recorded = metadata.recorded_tokens
        await self.buffered_write(
            CappedReplyRow(
                **capped_reply.model_dump(),
                conversation_id=metadata.conversation_id,
                turn_index=metadata.turn_index,
                x_request_id=metadata.x_request_id,
                outside_slice=metadata.outside_slice,
                max_tokens=metadata.reply_end.max_tokens,
                output_tokens=metrics.get("output_sequence_length"),
                reasoning_tokens=metrics.get("reasoning_token_count"),
                recorded_output_tokens=recorded and recorded.output,
                finish_reason=metadata.reply_end.finish_reason,
            )
        )

    async def summarize(self) -> list[MetricResult]:
        return []

    async def finalize(self) -> None:
        """Flush buffered rows before the run's results are published."""
        await self._close_file()
