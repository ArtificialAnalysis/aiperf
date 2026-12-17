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
from aiperf.metrics.loop_fairness import fairness
from aiperf.metrics.loop_scoring import RequestRow, waiting_inside

PERIOD_NS = 300 * NANOS_PER_SECOND
"""Repeats and first-time turns are compared within 5 minutes, as a server's speed moves over an hour."""
LEAST_COMPARED_S, LEAST_COMPARED_REQUESTS = 1000, 100
"""What a ratio has to rest on, of the scarcer kind. On less, one long reply can decide it: a healthy server has read
2.12 on three repeats."""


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
        output_speed=_output_speeds(replies),
        duration_s=_spread(
            (_last_token_ns(row) - row.start_ns) / NANOS_PER_SECOND for row in replies
        ),
        input_tokens=_spread(row.prompt_tokens for row in replies),
        cached_input_tokens=_spread(_cached_tokens(replies)),
        output_tokens=_spread(
            row.output_tokens if row.replied else None for row in replies
        ),
        reasoning_tokens=_spread(row.reasoning_tokens for row in replies),
        repeat_speed=repeat_speed(rows, window),
        fairness=fairness(rows, window),
    )


def repeat_speed(
    rows: Iterable[RequestRow], window: MeasuringWindow | None
) -> RepeatSpeed | None:
    """How fast the server answered turns it had already been sent in the run, against turns it had not.

    A user past its slice replays the next user's, so what it sends is a repeat, and a server could know one by its
    text. Serving them faster would raise the all-traffic speed, and no check would show it. The two are compared
    within 5-minute periods, each weighted by the waiting it has of the scarcer kind.

    On a fast server the first-time turns run out early, and the repeats after that have nothing to be compared with:
    ``compared_pct`` says how much was. A ratio near 1 on a small share of the repeats clears no one.

    None when measuring never started, or no turn was sent twice.
    """
    if window is None:
        return None
    sent: set[tuple[str | None, int | None]] = set()
    # Output tokens, waiting and requests, for first-time turns and for repeats, by period
    periods: dict[int, tuple[list[float], list[float]]] = defaultdict(
        lambda: ([0.0, 0.0, 0], [0.0, 0.0, 0])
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
        kind[2] += 1
    repeated_s = sum(again[1] for _, again in periods.values())
    if not repeated_s:
        return None
    waiting_s = repeated_s + sum(first[1] for first, _ in periods.values())
    both = [(first, again) for first, again in periods.values() if all((*first, *again))]  # fmt: skip
    weights = [min(first[1], again[1]) for first, again in both]
    ratios = [(again[0] / again[1]) / (first[0] / first[1]) for first, again in both]
    requests = sum(min(first[2], again[2]) for first, again in both)
    enough = sum(weights) >= LEAST_COMPARED_S and requests >= LEAST_COMPARED_REQUESTS
    return RepeatSpeed(
        ratio=math.exp(np.average(np.log(ratios), weights=weights)) if enough else None,
        compared_requests=requests,
        compared_pct=100 * sum(again[1] for _, again in both) / repeated_s,
        compared_waiting_s=sum(weights),
        share_of_waiting_pct=100 * repeated_s / waiting_s,
    )


def _last_token_ns(row: RequestRow) -> int:
    return row.end_ns if row.content_end_ns is None else row.content_end_ns


def _first_token_s(row: RequestRow) -> float | None:
    if row.first_token_ns is None:
        return None
    return (row.first_token_ns - row.start_ns) / NANOS_PER_SECOND


def _output_speeds(replies: list[RequestRow]) -> Spread | None:
    """Output tokens per second after the first token, of each reply that has time after it.

    The mean is all those tokens over all that time. A plain mean of the speeds is ruled by the few replies that
    arrive whole, at a million tokens a second: 16 of 25,000 took one real run's from 50 to 517.
    """
    written = [
        (row.output_tokens - 1, _last_token_ns(row) - row.first_token_ns)
        for row in replies
        if row.first_token_ns is not None and row.output_tokens > 1
    ]
    written = [(tokens, took_ns) for tokens, took_ns in written if took_ns > 0]
    speeds = _spread(tokens * NANOS_PER_SECOND / took_ns for tokens, took_ns in written)
    if speeds is None:
        return None
    tokens, took_ns = (sum(column) for column in zip(*written, strict=True))
    return speeds.model_copy(update={"mean": tokens * NANOS_PER_SECOND / took_ns})


def _cached_tokens(replies: list[RequestRow]) -> list[float | None]:
    """Each reply's cached tokens. Some SGLang builds leave the count out when it is zero: once a reply has carried
    one, none means zero, as the cache check reads it too."""
    given = [row.cached_tokens for row in replies]
    reported = any(count is not None for count in given)
    return [0 if count is None and reported else count for count in given]


def _spread(values: Iterable[float | None]) -> Spread | None:
    """The spread of the values there are; None when no request has one."""
    given = np.array([value for value in values if value is not None], dtype=float)
    if not given.size:
        return None
    p50, p90, p99 = np.percentile(given, (50, 90, 99))
    return Spread(count=given.size, mean=given.mean(), p50=p50, p90=p90, p99=p99)
