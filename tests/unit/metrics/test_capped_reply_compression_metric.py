# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import random

import pytest
from pytest import param

from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponse, TextResponseData
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.capped_reply_compression_metric import (
    CappedReplyCompressionMetric,
)
from tests.unit.metrics.conftest import create_record

LOOPING = "Wait, let me check that again. " * 200
VARIED = "".join(random.Random(0).choices("abcdefghijklmnopqrstuvwxyz ", k=6000))


def compression_of(
    text: str,
    *,
    output_tokens: int = 64,
    max_tokens: int | None = 64,
    finish_reason: str | None = None,
) -> float:
    record = create_record()
    record.responses = [ParsedResponse(perf_ns=150, data=TextResponseData(text=text))]
    record.request.request_info.max_tokens = max_tokens
    record.finish_reason = finish_reason
    return CappedReplyCompressionMetric().parse_record(
        record, MetricRecordDict({"output_sequence_length": output_tokens})
    )


def test_capped_reply_compression_tells_a_looping_reply_from_a_varied_one() -> None:
    assert compression_of(LOOPING) > 80
    assert 0 < compression_of(VARIED) < 60


def test_capped_reply_compression_short_text_is_never_negative() -> None:
    assert compression_of("ok") == 0


@pytest.mark.parametrize(
    "max_tokens",
    [param(1000, id="below-the-cap-sent"), param(None, id="no-cap-sent")],
)  # fmt: skip
def test_capped_reply_compression_server_cut_reply_is_measured(
    max_tokens: int | None,
) -> None:
    assert compression_of(LOOPING, max_tokens=max_tokens, finish_reason="length") > 80


def test_capped_reply_compression_reply_that_ended_by_itself_has_no_value() -> None:
    with pytest.raises(NoMetricValue):
        compression_of(LOOPING, output_tokens=10, finish_reason="stop")
