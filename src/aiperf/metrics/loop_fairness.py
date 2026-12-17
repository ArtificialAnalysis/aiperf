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
LEAST_REQUESTS = 500
"""Under this many in the window, how evenly users were served cannot be told from what they happened to send."""
ROUNDS = 5
"""How often the averages are taken again with each user's own slowness left out. After five they hardly move."""


def fairness(rows: list[RequestRow], window: MeasuringWindow | None) -> Fairness | None:
    """Each user's expected waiting over its actual waiting, and how far apart the users are in that.

    A request is expected to take what requests like it took on average in the same run: up to its first token, those
    with as much for the server to read; from there, as long for each token as those with a prompt as long. Nothing
    from outside the run is used, so a server that is slow for everyone is not unfair.

    A user served slowly raises the average of the very requests it sends, so that slowing the users with the longest
    prompts would make long prompts look slow and hide it. The averages are therefore taken again, with each request's
    time scaled by how its user was served, until the two agree.

    The score is the harmonic mean of the users' figures over their mean. It is 100 when all are equal, and falls the
    further apart they are. None with no measuring window, for fewer than two users, or for under 500 requests.
    """
    if window is None:
        return None
    sent = [
        (row, prompt, unread, waiting_ns)
        for row, prompt, unread in _with_sizes(rows)
        if (waiting_ns := waiting_inside(row, window))
    ]
    lanes, user = np.unique([row.lane for row, *_ in sent], return_inverse=True)
    if len(lanes) < 2 or len(sent) < LEAST_REQUESTS:
        return None
    service = _service(sent, user)
    middle = np.median(service)
    slowest, fastest = int(np.argmin(service)), int(np.argmax(service))
    return Fairness(
        score=100 * len(service) / np.sum(1 / service) / np.mean(service),
        users=len(service),
        slowest_user=int(lanes[slowest]),
        slowest_user_pct=100 * service[slowest] / middle,
        fastest_user=int(lanes[fastest]),
        fastest_user_pct=100 * service[fastest] / middle,
    )


def _service(
    sent: list[tuple[RequestRow, int, int, int]], user: np.ndarray
) -> np.ndarray:
    """Each user's expected waiting over its actual waiting, inside the window."""
    rows = [row for row, *_ in sent]
    waiting_ns = np.array([inside for *_, inside in sent], float)
    inside_window = waiting_ns / [row.end_ns - row.start_ns for row in rows]
    waited_ns = np.bincount(user, waiting_ns)
    to_first_ns = np.array([_to_first_token_ns(row) for row in rows], float)
    writing_ns = [row.end_ns - row.start_ns for row in rows] - to_first_ns
    tokens = np.array([row.output_tokens for row in rows], float)
    by_unread = _groups(np.array([unread for _, _, unread, _ in sent], float))
    by_prompt = _groups(np.array([prompt for _, prompt, *_ in sent], float))
    service = np.ones(len(waited_ns))
    for _ in range(ROUNDS):
        scale = service[user]
        to_first = _averages(by_unread, of=to_first_ns * scale, per=np.ones(len(rows)))
        per_token = _averages(by_prompt, of=writing_ns * scale, per=tokens)
        expected_ns = to_first + tokens * per_token
        service = np.bincount(user, expected_ns * inside_window) / waited_ns
    return service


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


def _to_first_token_ns(row: RequestRow) -> int:
    """A request that got no first token waited for one to its end."""
    first_ns = row.end_ns if row.first_token_ns is None else row.first_token_ns
    return min(first_ns, row.end_ns) - row.start_ns


def _groups(sizes: np.ndarray) -> np.ndarray:
    """The group of each request. They hold as many requests each, by size; those of one size are never parted."""
    count = max(1, min(GROUPS, len(sizes) // LEAST_IN_GROUP))
    cuts = np.quantile(sizes, np.arange(1, count) / count)
    return np.searchsorted(cuts, sizes, side="left")


def _averages(group: np.ndarray, *, of: np.ndarray, per: np.ndarray) -> np.ndarray:
    """For each request, the sum of ``of`` over the sum of ``per`` in its group."""
    return (np.bincount(group, of) / np.maximum(np.bincount(group, per), 1))[group]
