# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import random
import string

import pytest

from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponse, ParsedResponseRecord, RequestRecord
from aiperf.common.models.record_models import (
    ReasoningResponseData,
    TextResponseData,
)
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.capped_reply_compression_metric import (
    CappedReplyCompressionMetric,
)


def parse(texts: list[str], output_tokens: int, max_tokens: int) -> float:
    record = ParsedResponseRecord(
        request=RequestRecord(
            model_name="test-model", start_perf_ns=0, timestamp_ns=0, end_perf_ns=100
        ),
        responses=[
            ParsedResponse(perf_ns=1 + index, data=TextResponseData(text=text))
            for index, text in enumerate(texts)
        ],
    )
    record_metrics = MetricRecordDict()
    record_metrics["output_sequence_length"] = output_tokens
    record_metrics["requested_osl"] = max_tokens
    return CappedReplyCompressionMetric().parse_record(record, record_metrics)


def test_parse_record_looping_capped_reply_compresses_over_80_pct() -> None:
    assert parse(["#####/" * 2000], output_tokens=1000, max_tokens=1000) > 95.0


def test_parse_record_varied_capped_reply_compresses_under_80_pct() -> None:
    rng = random.Random(0)
    text = "".join(rng.choice(string.ascii_letters + " ") for _ in range(8000))
    assert parse([text], output_tokens=1000, max_tokens=1000) < 80.0


def test_parse_record_reply_under_cap_has_no_value() -> None:
    with pytest.raises(NoMetricValue):
        parse(["#####/" * 2000], output_tokens=999, max_tokens=1000)


def test_parse_record_counts_reasoning_text() -> None:
    record = ParsedResponseRecord(
        request=RequestRecord(
            model_name="test-model", start_perf_ns=0, timestamp_ns=0, end_perf_ns=100
        ),
        responses=[
            ParsedResponse(
                perf_ns=1, data=ReasoningResponseData(reasoning="W O R K " * 2000)
            )
        ],
    )
    record_metrics = MetricRecordDict()
    record_metrics["output_sequence_length"] = 1000
    record_metrics["requested_osl"] = 1000
    assert CappedReplyCompressionMetric().parse_record(record, record_metrics) > 95.0
