# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``waits_for``: a turn that names the request of another session it waits for."""

from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.common.models import ReplayTurnReference
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader, DagLoadError
from tests.unit.conftest import make_run_from_cli


def write_sessions(path: Path, main: list[dict], sub: list[dict], *others: Any) -> Path:
    """A main conversation whose turn 0 starts a subagent that its last turn joins, and any other sessions."""
    sessions = {"main": main, "sub": sub} | dict(others)
    lines = [
        {
            "session_id": sid,
            "turns": [
                {"messages": [{"role": "user", "content": f"{sid} {i}"}]} | turn
                for i, turn in enumerate(turns)
            ],
        }
        for sid, turns in sessions.items()
    ]
    path.write_bytes(b"\n".join(orjson.dumps(line) for line in lines))
    return path


def spawn(join_at: int) -> dict:
    return {"spawns": [{"children": ["sub"], "join_at": join_at}]}


def waits(session_id: str, turn: int) -> dict:
    return {"waits_for": [{"session_id": session_id, "turn": turn}]}


def test_waits_for_becomes_the_turns_replay_predecessors(tmp_path: Path) -> None:
    """The main agent waits for the subagent's first answer, then gives it more work, which the subagent waits for."""
    path = write_sessions(
        tmp_path / "a.dag.jsonl",
        main=[spawn(3), waits("sub", 1), {}, {}],
        sub=[{}, {}, waits("main", 2), {}],
    )

    sessions = {c.session_id: c for c in DagJsonlLoader(path).load()}

    main, sub = sessions["main"].metadata(), sessions["sub"].metadata()
    assert [t.replay_predecessors for t in main.turns] == [
        [],
        [ReplayTurnReference(conversation_id="sub", turn_index=1)],
        [],
        [],
    ]
    assert sub.turns[2].replay_predecessors == [
        ReplayTurnReference(conversation_id="main", turn_index=2)
    ]


@pytest.mark.parametrize(
    ("main", "sub", "message"),
    [
        param([spawn(2), waits("nobody", 0), {}], [{}], "not a request of its session tree", id="unknown-session"),
        param([spawn(2), waits("other", 0), {}], [{}], "not a request of its session tree", id="another-tree"),
        param([spawn(2), waits("sub", 1), {}], [{}], "not a request of its session tree", id="no-such-turn"),
        param([spawn(2), waits("sub", 0), {}], [waits("main", 1)], "wait for each other", id="circle"),
        # The subagent is started by the turn that waits for it.
        param([{} | spawn(2) | waits("sub", 0), {}, {}], [{}], "wait for each other", id="waits-for-what-it-starts"),
        # The main agent joins the subagent at a turn that the subagent waits for.
        param([spawn(1), {}, {}], [{}, waits("main", 1)], "wait for each other", id="against-a-join"),
        param([spawn(2), waits("sub", 0) | {"timestamp": 1}, {}], [{"timestamp": 2}], "recorded after it", id="recorded-later"),
        param([spawn(2) | {"timestamp": 5}, waits("sub", 0) | {"timestamp": 9}, {}], [{"timestamp": 3}], "before the turn that starts", id="recorded-before-it-starts"),
        param([spawn(1), waits("sub", 0), spawn(3), {}], [{}], "'sub' is not", id="started-twice"),
        param([spawn(2), waits("sub", 0), {}], [{"spawns": ["other"]}, {}], "'other' is not", id="a-subagents-subagent"),
    ],
)  # fmt: skip
def test_waits_for_that_could_never_be_met_is_refused(
    tmp_path: Path, main: list[dict], sub: list[dict], message: str
) -> None:
    path = write_sessions(tmp_path / "a.dag.jsonl", main, sub, ("other", [{}]))

    with pytest.raises(DagLoadError, match=message):
        DagJsonlLoader(path).load()


@pytest.mark.parametrize(("scenario", "refused"), [("agentperf-v2", False), (None, True)])  # fmt: skip
def test_waits_for_is_refused_outside_the_scenario_that_replays_it(
    tmp_path: Path, scenario: str | None, refused: bool
) -> None:
    path = write_sessions(
        tmp_path / "a.dag.jsonl", main=[spawn(2), waits("sub", 0), {}], sub=[{}]
    )
    run = make_run_from_cli(CLIConfig(model_names=["m"], urls=["http://localhost:8000"]))  # fmt: skip
    run.cfg.scenario = scenario
    loader = DagJsonlLoader(path, run=run)

    if refused:
        with pytest.raises(DagLoadError, match="only --scenario agentperf-v2 replays"):
            loader.load()
    else:
        assert len(loader.load()) == 2


def test_waits_for_in_a_session_with_a_subagent_started_before_it_is_refused(
    tmp_path: Path,
) -> None:
    path = write_sessions(tmp_path / "a.dag.jsonl", main=[{}, waits("sub", 0)], sub=[{}])  # fmt: skip
    main, sub = map(orjson.loads, path.read_bytes().splitlines())
    main["pre_session_spawns"] = ["sub"]
    path.write_bytes(orjson.dumps(main) + b"\n" + orjson.dumps(sub))

    with pytest.raises(DagLoadError, match="'sub' is not"):
        DagJsonlLoader(path).load()
