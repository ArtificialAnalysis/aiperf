# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import MagicMock

import orjson
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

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
    users: int | None, subset: str = "some-model/sets"
) -> AgentPerfV2Loader:
    run = MagicMock()
    run.cfg.get_profiling_phases.return_value = [MagicMock(concurrency=users)]
    return AgentPerfV2Loader(run=run, hf_dataset_name="org/dataset", hf_subset=subset)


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


def test_find_rung_user_count_in_no_rung_is_refused_with_the_points(
    hub: MagicMock,
) -> None:
    with pytest.raises(DatasetLoaderError, match="1, 4, 8, 16, 32"):
        make_loader(users=12)._find_rung()


def test_find_rung_file_other_than_sets_has_no_rung(hub: MagicMock) -> None:
    rung = make_loader(users=16, subset="some-model/public")._find_rung()

    assert rung is None
    hub.assert_not_called()


def test_find_rung_dataset_without_rungs_json_has_no_rung(hub: MagicMock) -> None:
    hub.side_effect = RemoteEntryNotFoundError("404", response=MagicMock())

    assert make_loader(users=16)._find_rung() is None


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
