# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from aiperf.metrics.cache_reporting_hint import CachedTokensWatch


def reply(turn: int, cached: int | None, *, conversation: str = "main", lane: int = 0, usage: bool = True, error: object = None):  # fmt: skip
    """One record, with the fields the watch reads."""
    metrics = {"usage_prompt_tokens": 100} if usage else {}
    if cached is not None:
        metrics["usage_prompt_cache_read_tokens"] = cached
    metadata = SimpleNamespace(lane=lane, conversation_id=conversation, turn_index=turn)
    return SimpleNamespace(metadata=metadata, metrics=metrics, error=error)


def test_watch_five_follow_on_replies_without_the_count_are_the_proof() -> None:
    watch = CachedTokensWatch()

    told = [watch.observe(reply(turn, None)) for turn in range(7)]

    # The first turn follows on from nothing. Told once, not at every reply after.
    assert told == [False] * 5 + [True, False]
    assert watch.missing


@pytest.mark.parametrize(
    "replies",
    [
        # As at the start: an SGLang build leaves the count out when it is zero.
        pytest.param([reply(3, None, lane=i) for i in range(64)], id="every-users-first-reply"),
        pytest.param([reply(i, 0) for i in range(9)], id="a-count-of-zero-is-a-report"),
        pytest.param([reply(i, None) for i in range(5)] + [reply(5, 90)] + [reply(i, None) for i in range(6, 12)], id="one-reply-with-it"),
        pytest.param([reply(i, None, usage=False) for i in range(9)], id="no-usage-at-all"),
        pytest.param([reply(i, None, error="boom") for i in range(9)], id="failed-requests"),
        pytest.param([reply(i, None, conversation=f"c{i}") for i in range(9)], id="nine-conversations-begun"),
    ],
)  # fmt: skip
def test_watch_these_replies_prove_nothing(replies: list) -> None:
    watch = CachedTokensWatch()

    assert not any(watch.observe(r) for r in replies)
    assert not watch.missing


def test_watch_a_count_that_comes_after_all_takes_it_back() -> None:
    watch = CachedTokensWatch()
    for turn in range(6):
        watch.observe(reply(turn, None))
    assert watch.missing

    assert watch.observe(reply(6, 500))
    assert not watch.missing
