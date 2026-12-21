# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import zlib

from aiperf.common.enums import GenericMetricUnit, MetricConsoleGroup, MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.common.models.record_models import reply_capped
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.output_sequence_length_metric import (
    OutputSequenceLengthMetric,
)


class CappedReplyCompressionMetric(BaseRecordMetric[float]):
    """Share of a capped reply's text that zlib removes; loops compress by over 80%."""

    tag = "capped_reply_compression"
    header = "Capped Reply Compression"
    short_header = "Capped Compression"
    unit = GenericMetricUnit.PERCENT
    flags = (
        MetricFlags.PRODUCES_TOKENS_ONLY
        | MetricFlags.INTERNAL
        | MetricFlags.CAPPED_REPLIES_ONLY
    )
    console_group = MetricConsoleGroup.NONE
    required_metrics = {OutputSequenceLengthMetric.tag}

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> float:
        output_tokens = record_metrics.get_or_raise(OutputSequenceLengthMetric)
        # The cap sent, when one was: a reply the server ended by "length" is capped with none.
        info = record.request.request_info
        max_tokens = info.max_tokens if info is not None else None
        if not reply_capped(output_tokens, max_tokens, record.finish_reason):
            raise NoMetricValue("Reply stopped before its cap.")
        text = "".join(
            response.data.get_text()
            for response in record.responses
            if response.data is not None
        ).encode()
        if not text:
            raise NoMetricValue("Capped reply has no text.")
        # zlib's header and checksum make short text grow, which would give a negative share.
        return max(0.0, 100.0 * (1.0 - len(zlib.compress(text)) / len(text)))
