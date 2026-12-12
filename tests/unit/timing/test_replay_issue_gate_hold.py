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
