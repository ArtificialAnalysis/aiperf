# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.exceptions import NoMetricValue
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.capped_reply_compression_metric import (
    CappedReplyCompressionMetric,
)
from aiperf.metrics.types.output_sequence_length_metric import (
    OutputSequenceLengthMetric,
)
from tests.unit.metrics.conftest import create_record


def record_sent_with_cap(max_tokens: int | None):
    record = create_record()
    record.request.request_info.max_tokens = max_tokens
    return record


def test_capped_reply_compression_text_zlib_grows_returns_zero() -> None:
    record_metrics = MetricRecordDict()
    record_metrics[OutputSequenceLengthMetric.tag] = 1

    compression = CappedReplyCompressionMetric().parse_record(
        record_sent_with_cap(1), record_metrics
    )

    assert compression == 0.0


def test_capped_reply_compression_reply_under_its_cap_has_no_value() -> None:
    record_metrics = MetricRecordDict()
    record_metrics[OutputSequenceLengthMetric.tag] = 10

    with pytest.raises(NoMetricValue):
        CappedReplyCompressionMetric().parse_record(
            record_sent_with_cap(64), record_metrics
        )


def test_capped_reply_compression_reply_the_server_says_it_cut_off_is_measured() -> (
    None
):
    record = record_sent_with_cap(64)
    record.finish_reason = "length"
    record_metrics = MetricRecordDict()
    record_metrics[OutputSequenceLengthMetric.tag] = 10

    compression = CappedReplyCompressionMetric().parse_record(record, record_metrics)

    assert compression == 0.0


def test_capped_reply_compression_reply_sent_for_load_is_measured_too() -> None:
    record = record_sent_with_cap(1)
    record.request.request_info.outside_slice = True
    record_metrics = MetricRecordDict()
    record_metrics[OutputSequenceLengthMetric.tag] = 1

    compression = CappedReplyCompressionMetric().parse_record(record, record_metrics)

    assert compression == 0.0


def test_capped_reply_compression_reply_cut_off_with_no_cap_sent_is_measured() -> None:
    record = record_sent_with_cap(None)
    record.finish_reason = "length"
    record_metrics = MetricRecordDict()
    record_metrics[OutputSequenceLengthMetric.tag] = 10

    compression = CappedReplyCompressionMetric().parse_record(record, record_metrics)

    assert compression == 0.0
