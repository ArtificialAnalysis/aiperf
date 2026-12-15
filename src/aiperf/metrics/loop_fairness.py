# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How evenly a loop run's server treated its users, after allowing for what each of them asked of it."""

from __future__ import annotations

import numpy as np

from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import Fairness
from aiperf.metrics.loop_scoring import RequestRow, waiting_inside

GROUPS, LEAST_IN_GROUP = 10, 30
"""A request is compared with others of similar size, in ten groups, or fewer where a group would hold under 30."""


def fairness(rows: list[RequestRow], window: MeasuringWindow | None) -> Fairness | None:
    """Each user's expected waiting over its actual waiting, and how far apart the users are in that.

    A request is expected to take what requests like it took on average in the same run: up to its first token, those
    with as much for the server to read; from there, as long for each token as those with a prompt as long. Nothing
    from outside the run is used, so a server that is slow for everyone is not unfair. Nor is one that puts short
    prompts first, as long as the users send a like mix of them.

    The score is the harmonic mean of the users' figures over their mean. It is 100 when all are equal, and falls the
    more users are served worse than the rest, and the worse they are. None with no measuring window, or when fewer
    than two users waited in it.
    """
    if window is None:
        return None
    sent = [
        (row, prompt, unread, waiting_ns)
        for row, prompt, unread in _with_sizes(rows)
        if (waiting_ns := waiting_inside(row, window))
    ]
    lanes, user = np.unique([row.lane for row, *_ in sent], return_inverse=True)
    if len(lanes) < 2:
        return None
    waiting_ns = np.array([inside for *_, inside in sent], float)
    inside_window = waiting_ns / [row.end_ns - row.start_ns for row, *_ in sent]
    expected_ns = _expected_ns(
        [row for row, *_ in sent],
        prompts=np.array([prompt for _, prompt, *_ in sent], float),
        unread=np.array([unread for *_, unread, _ in sent], float),
    )
    service = np.bincount(user, expected_ns * inside_window) / np.bincount(user, waiting_ns)  # fmt: skip
    slowest = int(np.argmin(service))
    return Fairness(
        score=100 * len(service) / np.sum(1 / service) / np.mean(service),
        users=len(service),
        slowest_user=int(lanes[slowest]),
        slowest_user_pct=100 * service[slowest] / np.median(service),
    )


def _with_sizes(rows: list[RequestRow]) -> list[tuple[RequestRow, int, int]]:
    """Each request with its prompt tokens, and those of them past its user's previous turn of the same conversation:
    what a server that kept the conversation still has to read.

    The recorded counts are used, which the server has no say in, and its own for a turn the dataset records none for.
    A request with neither is left out.
    """
    previous: dict[tuple[int, str | None], int] = {}
    sized = []
    for row in sorted(rows, key=lambda row: row.start_ns):
        prompt = int(row.recorded_input or row.prompt_tokens or 0)
        if row.lane is None or not prompt:
            continue
        key = (row.lane, row.conversation_id)
        sized.append((row, prompt, max(prompt - previous.get(key, 0), 0)))
        previous[key] = prompt
    return sized


def _expected_ns(
    rows: list[RequestRow], *, prompts: np.ndarray, unread: np.ndarray
) -> np.ndarray:
    """How long each request would have taken if it had been served as requests like it were on average."""
    count = max(1, min(GROUPS, len(rows) // LEAST_IN_GROUP))
    to_first_ns = np.array([_to_first_token_ns(row) for row in rows], float)
    writing_ns = [row.end_ns - row.start_ns for row in rows] - to_first_ns
    tokens = np.array([row.output_tokens for row in rows], float)
    to_first = _averages(unread, count, of=to_first_ns, per=np.ones(len(rows)))
    per_token = _averages(prompts, count, of=writing_ns, per=tokens)
    return to_first + tokens * per_token


def _to_first_token_ns(row: RequestRow) -> int:
    """A failed request, or one that got no first token, waited for one to its end."""
    if row.failed or row.first_token_ns is None:
        return row.end_ns - row.start_ns
    return min(row.first_token_ns, row.end_ns) - row.start_ns


def _averages(
    sizes: np.ndarray, count: int, *, of: np.ndarray, per: np.ndarray
) -> np.ndarray:
    """For each request, the sum of ``of`` over the sum of ``per`` in its group. The groups hold as many requests
    each, by size; requests of one size are never parted."""
    cuts = np.quantile(sizes, np.arange(1, count) / count)
    group = np.searchsorted(cuts, sizes, side="left")
    return (
        np.bincount(group, of, count) / np.maximum(np.bincount(group, per, count), 1)
    )[group]
