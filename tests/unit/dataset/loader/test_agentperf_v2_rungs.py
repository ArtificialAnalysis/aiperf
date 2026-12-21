# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import MagicMock

import orjson
import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.dataset.loader import agentperf_v2
from aiperf.dataset.loader.agentperf_v2 import AgentPerfV2Loader

COMMIT = "462a8ffbe2ea37475d03d40774e1b32b6cf364a6"
RUNGS = {
    "rungs": [
        {"points": [1, 4, 8], "hours": 11.3, "requests": 2855},
        {"points": [16, 32], "hours": 21.3, "requests": 5518},
    ]
}  # fmt: skip


def make_loader(
    users: int | None,
    subset: str = "some-model/sets",
    scenario: str | None = "agentperf-v2",
    revision: str | None = None,
) -> AgentPerfV2Loader:
    run = MagicMock()
    run.cfg.scenario = scenario
    run.cfg.get_profiling_phases.return_value = [MagicMock(concurrency=users)]
    return AgentPerfV2Loader(
        run=run, hf_dataset_name="org/dataset", hf_subset=subset, hf_revision=revision
    )


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A Hugging Face cache holding some-model/rungs.json at one commit."""
    rungs_path = tmp_path / "snapshots" / COMMIT / "some-model" / "rungs.json"
    rungs_path.parent.mkdir(parents=True)
    rungs_path.write_bytes(orjson.dumps(RUNGS))
    download = MagicMock(return_value=str(rungs_path))
    monkeypatch.setattr(agentperf_v2, "hf_hub_download", download)
    return download


def test_find_rung_user_count_in_a_rung_gives_its_hours_requests_and_commit(
    hub: MagicMock,
) -> None:
    rung = make_loader(users=32)._find_rung()

    assert rung == (COMMIT, 21.3, 5518)


@pytest.mark.parametrize(
    ("users", "hours", "requests"),
    [
        pytest.param(2, 11.3, 2855, id="between-two-points-of-one-rung"),
        pytest.param(12, 21.3, 5518, id="between-two-rungs-replays-the-next-one-up"),
        pytest.param(20, 21.3, 5518, id="between-the-points-of-the-last-rung"),
    ],
)  # fmt: skip
def test_find_rung_user_count_between_points_replays_the_rung_of_the_next_point_up(
    hub: MagicMock, users: int, hours: float, requests: int
) -> None:
    # That rung was sized for more users, so each user's slice is longer than the dataset meant, never shorter.
    rung = make_loader(users=users)._find_rung()

    assert rung == (COMMIT, hours, requests)


def test_find_rung_rungs_json_with_no_rungs_is_refused_with_its_name(
    hub: MagicMock,
) -> None:
    Path(hub.return_value).write_bytes(orjson.dumps({"rungs": []}))

    with pytest.raises(DatasetLoaderError, match="rungs.json"):
        make_loader(users=4)._find_rung()


def test_find_rung_file_other_than_sets_is_refused_under_the_loop_scenario(
    hub: MagicMock,
) -> None:
    # Its loop would follow the scenario's own rules, not a rung, and still read as a valid submission.
    with pytest.raises(DatasetLoaderError, match="--hf-subset some-model/sets"):
        make_loader(users=16, subset="some-model/public")._find_rung()

    hub.assert_not_called()


def test_find_rung_dataset_without_rungs_json_is_refused_under_the_loop_scenario(
    hub: MagicMock,
) -> None:
    hub.side_effect = EntryNotFoundError("404")

    with pytest.raises(DatasetLoaderError, match="has no some-model/rungs.json"):
        make_loader(users=16)._find_rung()


def test_find_rung_run_with_no_loop_scenario_looks_for_no_rung(hub: MagicMock) -> None:
    # Any user count loads, and nothing claims a rung the run does not replay.
    assert make_loader(users=12, scenario=None)._find_rung() is None
    hub.assert_not_called()


def test_find_rung_rungs_json_of_another_shape_is_refused_with_its_name(
    hub: MagicMock, tmp_path: Path
) -> None:
    Path(hub.return_value).write_bytes(orjson.dumps({"sets": []}))

    with pytest.raises(DatasetLoaderError, match="is not a list of rungs"):
        make_loader(users=16)._find_rung()


def test_find_rung_offline_without_rungs_json_in_the_cache_is_refused(
    hub: MagicMock,
) -> None:
    hub.side_effect = LocalEntryNotFoundError("not cached, and the Hub is unreachable")

    with pytest.raises(DatasetLoaderError, match="hf download"):
        make_loader(users=16)._find_rung()


def test_find_rung_takes_the_user_count_of_the_first_profiling_phase(
    hub: MagicMock,
) -> None:
    loader = make_loader(users=4)
    loader.run.cfg.get_profiling_phases.return_value.append(MagicMock(concurrency=32))

    assert loader._find_rung() == (COMMIT, 11.3, 2855)


@pytest.mark.parametrize("revision", [None, "v1"])
@pytest.mark.parametrize(
    ("scenario", "sessions_come_from_the_rungs_commit"),
    [
        pytest.param("agentperf-v2", True, id="with-a-rung"),
        pytest.param(None, False, id="with-no-rung"),
    ],
)  # fmt: skip
async def test_load_dataset_takes_the_version_asked_for_or_the_latest(
    hub: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
    scenario: str | None,
    sessions_come_from_the_rungs_commit: bool,
) -> None:
    monkeypatch.setattr(agentperf_v2, "DagJsonlLoader", MagicMock())
    loader = make_loader(users=16, scenario=scenario, revision=revision)

    await loader.load_dataset()

    asked = {
        call.kwargs["filename"]: call.kwargs["revision"] for call in hub.mock_calls
    }
    if sessions_come_from_the_rungs_commit:
        assert asked == {
            "some-model/rungs.json": revision,
            "some-model/sets.dag.jsonl": COMMIT,
        }
    else:
        assert asked == {"some-model/sets.dag.jsonl": revision}


@pytest.mark.parametrize(
    ("revision", "command_ends_with"),
    [
        pytest.param(None, "--repo-type dataset$", id="latest"),
        pytest.param("v1", "--repo-type dataset --revision v1$", id="version"),
    ],
)  # fmt: skip
def test_find_rung_offline_message_names_the_version_to_download(
    hub: MagicMock, revision: str | None, command_ends_with: str
) -> None:
    hub.side_effect = LocalEntryNotFoundError("not cached, and the Hub is unreachable")

    with pytest.raises(DatasetLoaderError, match=command_ends_with):
        make_loader(users=16, revision=revision)._find_rung()
