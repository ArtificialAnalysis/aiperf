# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.common.models import (
    ParsedResponse,
    ParsedResponseRecord,
    ReasoningResponseData,
    TextResponseData,
    ToolCallResponseData,
)
from aiperf.common.models.dataset_models import RecordedTokens
from aiperf.common.models.record_models import BaseResponseData, ReplyEnd
from aiperf.config import BenchmarkRun
from aiperf.post_processors.capped_replies_jsonl_writer import CappedRepliesJSONLWriter
from aiperf.post_processors.metric_record_processor import MetricRecordProcessor
from tests.unit.metrics.conftest import create_record
from tests.unit.post_processors.conftest import aiperf_lifecycle, create_metric_metadata


class UnreadableData(BaseResponseData):
    """Reply data whose text cannot be read."""

    def get_text(self) -> str:
        raise TypeError("content is a list")


@pytest.fixture
def loop_run(mock_run: BenchmarkRun, tmp_path: Path) -> BenchmarkRun:
    mock_run.cfg.scenario = "agentperf-v2"
    mock_run.cfg.artifacts.dir = tmp_path
    return mock_run


def reply(*data: BaseResponseData, output_tokens: int) -> ParsedResponseRecord:
    record = create_record(output_tokens_per_response=output_tokens)
    record.request.request_info.max_tokens = 64
    record.responses = [
        ParsedResponse(perf_ns=150 + at, data=part) for at, part in enumerate(data)
    ]
    return record


async def exported_rows(
    run: BenchmarkRun, record: ParsedResponseRecord
) -> list[dict[str, Any]]:
    """The capped replies file's lines, after one reply went through both of its steps."""
    metadata = create_metric_metadata(conversation_id="session-1", turn_index=3)
    metadata.reply_end = ReplyEnd(max_tokens=64, finish_reason=record.finish_reason)
    metadata.recorded_tokens = RecordedTokens(input=900, output=50)
    data = await MetricRecordProcessor(run).process_record(record, metadata)
    async with aiperf_lifecycle(CappedRepliesJSONLWriter(run=run)) as writer:
        await writer.process_record(data)
        await writer.finalize()
    output_file = run.cfg.artifacts.capped_replies_jsonl_file
    if not output_file.exists():
        return []
    return [orjson.loads(line) for line in output_file.read_bytes().splitlines()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("last_part", "cut_off_in"),
    [
        param(ReasoningResponseData(reasoning="and so the last thought"), "reasoning", id="reasoning"),
        param(TextResponseData(text="and so the last word"), "answer", id="answer"),
        param(ToolCallResponseData(tool_call_text='{"path": "src/ma'), "tool_call", id="tool-call"),
    ],
)  # fmt: skip
async def test_capped_replies_file_holds_the_end_of_a_capped_reply(
    loop_run: BenchmarkRun, last_part: BaseResponseData, cut_off_in: str
) -> None:
    start = ReasoningResponseData(reasoning="Let me check. " * 300)

    [row] = await exported_rows(loop_run, reply(start, last_part, output_tokens=64))

    assert row["cut_off_in"] == cut_off_in
    assert row["text_tail"].endswith(last_part.get_text())
    assert len(row["text_tail"]) == 2000
    assert row["compression_pct"] > 80
    assert (row["conversation_id"], row["turn_index"]) == ("session-1", 3)
    assert (row["max_tokens"], row["recorded_output_tokens"]) == (64, 50)


@pytest.mark.asyncio
async def test_capped_replies_file_leaves_out_a_reply_that_ended_by_itself(
    loop_run: BenchmarkRun,
) -> None:
    record = reply(TextResponseData(text="Done."), output_tokens=10)

    assert await exported_rows(loop_run, record) == []


@pytest.mark.asyncio
async def test_capped_reply_whose_text_cannot_be_read_keeps_its_metrics(
    loop_run: BenchmarkRun,
) -> None:
    record = reply(UnreadableData(), output_tokens=64)
    metadata = create_metric_metadata()
    metadata.reply_end = ReplyEnd(max_tokens=64)

    data = await MetricRecordProcessor(loop_run).process_record(record, metadata)

    assert data.metrics["output_sequence_length"] == 64
    assert data.capped_reply is None
