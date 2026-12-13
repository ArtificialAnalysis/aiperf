# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gate's hold: turns queued unsent for a loop's start, and what becomes of them when sending stops."""

import pytest

from aiperf.credit.structs import TurnToSend
from aiperf.timing.replay_dependencies import ReplayIssueGate


def turn(correlation_id: str, agent_depth: int = 0) -> TurnToSend:
    return TurnToSend(
        conversation_id="session-0",
        x_correlation_id=correlation_id,
        turn_index=1,
        num_turns=4,
        agent_depth=agent_depth,
    )


class Sends:
    """Stands in for the issuer: notes each turn sent, and each subagent whose parent is told it was refused."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.refused: list[str] = []

    def issue(self, name: str):
        async def send() -> bool:
            self.sent.append(name)
            return True

        return send

    async def child_refused(self, correlation_id: str) -> None:
        self.refused.append(correlation_id)


def holding_gate(sends: Sends) -> ReplayIssueGate:
    gate = ReplayIssueGate(None)
    gate.set_child_refused(sends.child_refused)
    gate.hold(lambda held: False)
    return gate


@pytest.mark.asyncio
async def test_release_sends_the_held_turns_in_the_order_they_were_submitted() -> None:
    sends = Sends()
    gate = holding_gate(sends)
    await gate.submit(turn("root"), sends.issue("root"))
    await gate.submit(turn("child", 1), sends.issue("child"), child_refusal_cleanup=True)  # fmt: skip
    assert sends.sent == []

    for send in gate.release():
        await send()

    assert sends.sent == ["root", "child"]
    assert sends.refused == []


@pytest.mark.asyncio
async def test_cancel_refuses_the_held_turns_and_sends_none() -> None:
    # A subagent's turn may be sent after sending stops, to finish what its parent began: one still held for the
    # start must not go out that way.
    sends = Sends()
    gate = holding_gate(sends)
    await gate.submit(turn("root"), sends.issue("root"))
    await gate.submit(turn("child", 1), sends.issue("child"), child_refusal_cleanup=True)  # fmt: skip

    await gate.cancel(notify_refused=True)

    assert sends.sent == []
    assert sends.refused == ["child"]
    assert gate.release() == []


@pytest.mark.asyncio
async def test_turn_that_would_be_held_after_a_cancel_is_refused_at_once() -> None:
    sends = Sends()
    gate = holding_gate(sends)
    await gate.cancel(notify_refused=True)

    accepted = await gate.submit(
        turn("late-child", 1), sends.issue("late-child"), child_refusal_cleanup=True
    )

    assert accepted is False
    assert sends.sent == []
    assert sends.refused == ["late-child"]


@pytest.mark.asyncio
async def test_cancel_of_a_gate_that_holds_nothing_leaves_later_turns_to_be_sent() -> (
    None
):
    sends = Sends()
    gate = ReplayIssueGate(None)

    await gate.cancel(notify_refused=True)
    accepted = await gate.submit(turn("root"), sends.issue("root"))

    assert accepted is True
    assert sends.sent == ["root"]


@pytest.mark.asyncio
async def test_turn_the_hold_would_let_through_is_refused_after_a_cancel_too() -> None:
    # A lane sending its first request again has its turns let through the hold. Once sending has stopped, its
    # subagent's turn must not go out that way.
    sends = Sends()
    gate = ReplayIssueGate(None)
    gate.set_child_refused(sends.child_refused)
    gate.hold(lambda held: True)
    await gate.cancel(notify_refused=True)

    accepted = await gate.submit(
        turn("child", 1), sends.issue("child"), child_refusal_cleanup=True
    )

    assert accepted is False
    assert sends.sent == []
    assert sends.refused == ["child"]


@pytest.mark.asyncio
async def test_gate_held_again_after_a_cancel_holds_and_releases_as_new() -> None:
    sends = Sends()
    gate = holding_gate(sends)
    await gate.cancel(notify_refused=True)

    gate.hold(lambda held: False)
    await gate.submit(turn("root"), sends.issue("root"))
    for send in gate.release():
        await send()

    assert sends.sent == ["root"]


@pytest.mark.asyncio
async def test_release_where_sends_the_picked_turns_and_goes_on_holding_the_rest() -> (
    None
):
    sends = Sends()
    gate = ReplayIssueGate(None)
    let_through: set[str] = set()
    gate.hold(lambda held: held.x_correlation_id in let_through)
    await gate.submit(turn("lane-5-child", 1), sends.issue("lane-5-child"))
    await gate.submit(turn("lane-6-child", 1), sends.issue("lane-6-child"))
    await gate.submit(turn("lane-5-other", 1), sends.issue("lane-5-other"))

    # Lane 5's first request has failed: its turns are let through from now on, and those queued are sent.
    let_through.update({"lane-5-child", "lane-5-other"})
    for send in gate.release_where(lambda held: held.x_correlation_id.startswith("lane-5")):  # fmt: skip
        await send()

    assert sends.sent == ["lane-5-child", "lane-5-other"]
    # The hold goes on: a new turn of another lane is queued, and the release sends both of that lane's.
    await gate.submit(turn("lane-6-later", 1), sends.issue("lane-6-later"))
    assert sends.sent == ["lane-5-child", "lane-5-other"]
    for send in gate.release():
        await send()
    assert sends.sent == ["lane-5-child", "lane-5-other", "lane-6-child", "lane-6-later"]  # fmt: skip


@pytest.mark.asyncio
async def test_release_where_puts_a_picked_turn_to_the_holds_test_again() -> None:
    # A picked turn that the hold would still refuse is queued again, not sent.
    sends = Sends()
    gate = holding_gate(sends)
    await gate.submit(turn("child", 1), sends.issue("child"))

    for send in gate.release_where(lambda held: True):
        await send()

    assert sends.sent == []
    for send in gate.release():
        await send()
    assert sends.sent == ["child"]


def test_release_where_on_a_gate_that_holds_nothing_returns_nothing() -> None:
    assert ReplayIssueGate(None).release_where(lambda held: True) == []
