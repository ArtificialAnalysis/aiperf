# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The figures a loop run publishes beside its speed, and how fast it served turns it had already been sent."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import (
    RepeatSpeed,
    RequestFigures,
    Spread,
)
from aiperf.metrics.loop_scoring import RequestRow, waiting_inside

PERIOD_NS = 300 * NANOS_PER_SECOND
"""Repeats and first-time turns are compared within 5 minutes, as a server's speed moves over an hour."""


def request_figures(
    rows: list[RequestRow], window: MeasuringWindow | None
) -> RequestFigures | None:
    """Each successful request in flight inside the measuring window, whole: the requests the all-traffic speed and
    the verdict count. None when measuring never started."""
    if window is None:
        return None
    replies = [
        row
        for row in rows
        if not row.failed and waiting_inside(row, window) is not None
    ]
    return RequestFigures(
        requests=len(replies),
        time_to_first_token_s=_spread(_first_token_s(row) for row in replies),
        output_speed=_spread(_output_speed(row) for row in replies),
        duration_s=_spread(
            (_last_token_ns(row) - row.start_ns) / NANOS_PER_SECOND for row in replies
        ),
        input_tokens=_spread(row.prompt_tokens for row in replies),
        cached_input_tokens=_spread(row.cached_tokens for row in replies),
        output_tokens=_spread(
            row.output_tokens if row.replied else None for row in replies
        ),
        reasoning_tokens=_spread(row.reasoning_tokens for row in replies),
        repeat_speed=repeat_speed(rows, window),
    )


def repeat_speed(
    rows: Iterable[RequestRow], window: MeasuringWindow | None
) -> RepeatSpeed | None:
    """How fast the server answered turns it had already been sent in the run, against turns it had not.

    A user past its slice replays the next user's, so what it sends is a repeat, and a server could know one by its
    text. Serving them faster would raise the all-traffic speed, and no check would show it. The two are compared
    within 5-minute periods, each weighted by the waiting it has of the scarcer kind. None when measuring never
    started, or no period has both.
    """
    if window is None:
        return None
    sent: set[tuple[str | None, int | None]] = set()
    # Output tokens and waiting, for first-time turns and for repeats, by period
    periods: dict[int, tuple[list[float], list[float]]] = defaultdict(
        lambda: ([0.0, 0.0], [0.0, 0.0])
    )
    for row in sorted(rows, key=lambda row: row.start_ns):
        turn = (row.conversation_id, row.turn_index)
        repeat = turn in sent
        sent.add(turn)
        if None in turn or not window.start_ns <= row.start_ns < window.end_ns:
            continue
        kind = periods[(row.start_ns - window.start_ns) // PERIOD_NS][repeat]
        kind[0] += row.output_tokens
        kind[1] += (row.end_ns - row.start_ns) / NANOS_PER_SECOND
    waiting = [sum(period[k][1] for period in periods.values()) for k in (0, 1)]
    both = [(first, again) for first, again in periods.values() if all((*first, *again))]  # fmt: skip
    if not both:
        return None
    weights = [min(first[1], again[1]) for first, again in both]
    ratios = [(again[0] / again[1]) / (first[0] / first[1]) for first, again in both]
    return RepeatSpeed(
        ratio=math.exp(np.average(np.log(ratios), weights=weights)),
        periods=len(both),
        compared_waiting_s=sum(weights),
        share_of_waiting_pct=100 * waiting[1] / sum(waiting),
    )


def _last_token_ns(row: RequestRow) -> int:
    return row.end_ns if row.content_end_ns is None else row.content_end_ns


def _first_token_s(row: RequestRow) -> float | None:
    if row.first_token_ns is None:
        return None
    return (row.first_token_ns - row.start_ns) / NANOS_PER_SECOND


def _output_speed(row: RequestRow) -> float | None:
    """Output tokens per second after the first token; None for a reply that has no time after it."""
    if row.first_token_ns is None or row.output_tokens <= 1:
        return None
    writing_ns = _last_token_ns(row) - row.first_token_ns
    return (row.output_tokens - 1) * NANOS_PER_SECOND / writing_ns if writing_ns > 0 else None  # fmt: skip


def _spread(values: Iterable[float | None]) -> Spread | None:
    """The spread of the values there are; None when no request has one."""
    given = np.array([value for value in values if value is not None], dtype=float)
    if not given.size:
        return None
    p50, p90, p99 = np.percentile(given, (50, 90, 99))
    return Spread(count=given.size, mean=given.mean(), p50=p50, p90=p90, p99=p99)
