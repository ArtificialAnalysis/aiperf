# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import zlib

from aiperf.common.enums import GenericMetricUnit, MetricConsoleGroup, MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.osl_mismatch_metrics import RequestedOSLMetric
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
        | MetricFlags.RUN_CHECKS_ONLY
    )
    console_group = MetricConsoleGroup.NONE
    required_metrics = {RequestedOSLMetric.tag, OutputSequenceLengthMetric.tag}

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> float:
        if record.request.request_info and record.request.request_info.outside_slice:
            raise NoMetricValue("Request sent for load, not measurement.")
        if record_metrics.get_or_raise(
            OutputSequenceLengthMetric
        ) < record_metrics.get_or_raise(RequestedOSLMetric):
            raise NoMetricValue("Reply stopped before max_tokens.")
        text = "".join(
            response.data.get_text()
            for response in record.responses
            if response.data is not None
        ).encode()
        if not text:
            raise NoMetricValue("Capped reply has no text.")
        # zlib's header and checksum make short text grow, which would give a negative share.
        return max(0.0, 100.0 * (1.0 - len(zlib.compress(text)) / len(text)))
