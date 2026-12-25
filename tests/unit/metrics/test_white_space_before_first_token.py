# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""White space that a server sends before the model has written anything is not the first token."""

import pytest

from aiperf.common.models import (
    ParsedResponse,
    ParsedResponseRecord,
    ReasoningResponseData,
    RequestRecord,
    TextResponseData,
    TokenCounts,
    Usage,
)
from aiperf.common.models.record_models import first_content_chunk_completion_tokens
from aiperf.metrics.types.decode_duration_metric import (
    DecodeDurationMetric,
    FullDecodeDurationMetric,
)
from aiperf.metrics.types.inter_chunk_latency_metric import InterChunkLatencyMetric
from aiperf.metrics.types.inter_token_latency_metric import (
    FullResponseInterTokenLatencyMetric,
    InterTokenLatencyMetric,
)
from aiperf.metrics.types.request_latency_metric import RequestLatencyMetric
from aiperf.metrics.types.time_to_first_output_token_metric import (
    TimeToFirstOutputTokenMetric,
)
from aiperf.metrics.types.ttft_metric import TTFTMetric
from aiperf.metrics.types.ttst_metric import TTSTMetric
from tests.unit.metrics.conftest import run_simple_metrics_pipeline


def reply(*pieces: tuple[int, TextResponseData | ReasoningResponseData], end: int):
    """A request sent at 1000 whose pieces arrive this long after it. Each piece is one token."""
    return ParsedResponseRecord(
        request=RequestRecord(
            model_name="test-model", start_perf_ns=1000, end_perf_ns=1000 + end
        ),
        responses=[ParsedResponse(perf_ns=1000 + at, data=data) for at, data in pieces],
        token_counts=TokenCounts(input=100, output=len(pieces)),
    )


def text(value: str) -> TextResponseData:
    return TextResponseData(text=value)


def test_white_space_before_the_first_token_starts_no_measure() -> None:
    record = reply(
        (2, text(" ")),
        (400, ReasoningResponseData(reasoning="Let")),
        (500, ReasoningResponseData(reasoning=" me")),
        (600, text("\n\n")),
        (800, text("Done")),
        end=1000,
    )

    results = run_simple_metrics_pipeline(
        [record],
        TTFTMetric.tag,
        TTSTMetric.tag,
        TimeToFirstOutputTokenMetric.tag,
        RequestLatencyMetric.tag,
        DecodeDurationMetric.tag,
        FullDecodeDurationMetric.tag,
        InterChunkLatencyMetric.tag,
        InterTokenLatencyMetric.tag,
        FullResponseInterTokenLatencyMetric.tag,
    )

    assert results[TTFTMetric.tag] == [400]
    assert results[TTSTMetric.tag] == [100]
    assert results[TimeToFirstOutputTokenMetric.tag] == [800]
    assert results[RequestLatencyMetric.tag] == [800]
    assert results[DecodeDurationMetric.tag] == [400]
    assert results[FullDecodeDurationMetric.tag] == [600]
    assert results[InterChunkLatencyMetric.tag] == [[100, 100, 200]]
    # Three of the five tokens came after the first one: the space came before it.
    assert results[InterTokenLatencyMetric.tag] == pytest.approx([400 / 3])
    assert results[FullResponseInterTokenLatencyMetric.tag] == pytest.approx([600 / 3])


def test_reply_of_white_space_alone_starts_with_its_first_piece() -> None:
    results = run_simple_metrics_pipeline(
        [reply((10, text(" ")), (30, text("\n")), end=40)],
        TTFTMetric.tag,
        TimeToFirstOutputTokenMetric.tag,
        InterChunkLatencyMetric.tag,
        InterTokenLatencyMetric.tag,
    )

    assert results[TTFTMetric.tag] == [10]
    assert results[TimeToFirstOutputTokenMetric.tag] == [10]
    assert results[InterChunkLatencyMetric.tag] == [[20]]
    assert results[InterTokenLatencyMetric.tag] == [20]


def test_visible_text_beside_white_space_in_one_piece_counts() -> None:
    results = run_simple_metrics_pipeline(
        [reply((10, text("\nHi")), (30, text(" ")), end=40)], TTFTMetric.tag
    )

    assert results[TTFTMetric.tag] == [10]


def test_tokens_of_the_first_piece_are_read_where_the_first_token_is() -> None:
    pieces = [
        ParsedResponse(perf_ns=at, data=text(value), usage=Usage(completion_tokens=n))
        for at, value, n in ((1, " ", 1), (2, "Hello there", 4), (3, "!", 5))
    ]

    assert first_content_chunk_completion_tokens(pieces) == 4
