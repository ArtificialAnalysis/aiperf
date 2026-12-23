# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's figures, read back from its exported per-request records alone."""

from __future__ import annotations

from pathlib import Path

from aiperf.common.models.loop_slice_times import LoopRun
from aiperf.common.models.pooled_speed_models import LoopScore
from aiperf.metrics.loop_scoring import (
    pooled_speed,
    read_request_rows,
    window_throughput,
)


def score_export(requests_file: Path, loop_run: LoopRun | None) -> LoopScore:
    """A run's figures, from its profile_export.jsonl and the loop_run in its results file.

    ``loop_run`` is None for a run that exported none. A run in which no request ended wrote no
    profile_export.jsonl, and is scored on no requests.
    """
    rows = list(read_request_rows(requests_file)) if requests_file.is_file() else []
    return LoopScore(
        pooled_speed=pooled_speed(rows, loop_run),
        window_throughput=window_throughput(rows, loop_run),
    )
