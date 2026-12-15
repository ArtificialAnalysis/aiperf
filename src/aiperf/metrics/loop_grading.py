# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run's figures, read back from its exported per-request records alone."""

from __future__ import annotations

from pathlib import Path

from aiperf.common.models.loop_slice_times import LoopRun
from aiperf.common.models.pooled_speed_models import LoopScore
from aiperf.metrics.loop_figures import request_figures
from aiperf.metrics.loop_scoring import (
    first_token_waits,
    pooled_speed,
    read_request_rows,
    server_silence,
    window_throughput,
)


def score_export(requests_file: Path, loop_run: LoopRun | None) -> LoopScore:
    """A run's figures, from its profile_export.jsonl and the loop_run in its results file.

    ``loop_run`` is None for a run that exported none. A run in which no request ended wrote no
    profile_export.jsonl, and is scored on no requests.
    """
    window = loop_run.window if loop_run else None
    rows = list(read_request_rows(requests_file)) if requests_file.is_file() else []
    # A file that comes with a loop_run was written by a client that names the lane on every row.
    named = loop_run is not None
    return LoopScore(
        request_rows=len(rows),
        pooled_speed=pooled_speed(rows, window),
        first_token_waits=first_token_waits(
            rows, window, every_row_names_its_lane=named
        ),
        window_throughput=window_throughput(rows, loop_run),
        request_figures=request_figures(rows, window),
        server_silence=server_silence(rows, loop_run),
    )
