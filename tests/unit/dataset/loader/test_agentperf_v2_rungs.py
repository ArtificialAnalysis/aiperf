# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import orjson
import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from pytest import param

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.dataset.loader import agentperf_v2
from aiperf.dataset.loader.agentperf_v2 import MANIFEST_FILE, AgentPerfV2Loader

COMMIT = "462a8ffbe2ea37475d03d40774e1b32b6cf364a6"
RUNGS = {
    "rungs": [
        {"points": [1, 4, 8], "hours": 11.3, "requests": 2855},
        {"points": [16, 32], "hours": 21.3, "requests": 5518},
    ]
}  # fmt: skip
RUNGS_FILE = "some-model/rungs.json"
SESSIONS_FILE = "some-model/sets.dag.jsonl"
SESSIONS = b'{"conversation_id": "s1", "turns": []}\n'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_loader(
    users: int | None,
    subset: str = "some-model/sets",
    scenario: str | None = "agentperf-v2",
) -> AgentPerfV2Loader:
    run = MagicMock()
    run.cfg.scenario = scenario
    run.cfg.get_profiling_phases.return_value = [MagicMock(concurrency=users)]
    return AgentPerfV2Loader(run=run, hf_dataset_name="org/dataset", hf_subset=subset)


def publish(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]
) -> dict[str, Any]:
    """Write ``files`` and a manifest.json that lists them, and make that manifest the one the client holds."""
    manifest = {"files": {name: {"sha256": sha256(data), "bytes": len(data)} for name, data in files.items()}}  # fmt: skip
    for name, data in files.items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_bytes(data)
    manifest_bytes = orjson.dumps(manifest)
    (snapshot / MANIFEST_FILE).write_bytes(manifest_bytes)
    monkeypatch.setattr(agentperf_v2, "DATASET_MANIFEST_SHA256", sha256(manifest_bytes))
    return manifest


class Parser:
    """Stands in for DagJsonlLoader: hashes the bytes it reads, as the parser does.

    ``Parser.before_read`` runs first, so a test can change the file after the client checked it.
    """

    before_read: Any = None

    def __init__(self, *, filename: str, **_: Any) -> None:
        self.path = Path(filename)
        self.file_sha256: str | None = None

    def load_dataset(self) -> dict[str, Any]:
        if Parser.before_read is not None:
            Parser.before_read(self.path)
        self.file_sha256 = sha256(self.path.read_bytes())
        return {}


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A Hugging Face cache holding the manifest, some-model/rungs.json and some-model/sets.dag.jsonl at one commit.

    ``hub.snapshot`` is the commit's folder. A file named in ``hub.offline`` is not cached, and the Hub cannot be
    reached; a file not in the folder is not in the repo.
    """
    snapshot = tmp_path / "snapshots" / COMMIT
    publish(
        snapshot,
        monkeypatch,
        {RUNGS_FILE: orjson.dumps(RUNGS), SESSIONS_FILE: SESSIONS},
    )

    def download(*, filename: str, **_: Any) -> str:
        if filename in hub.offline:
            raise LocalEntryNotFoundError("not cached, and the Hub is unreachable")
        if not (snapshot / filename).is_file():
            raise EntryNotFoundError("404")
        return str(snapshot / filename)

    hub = MagicMock(side_effect=download)
    hub.snapshot = snapshot
    hub.offline = set()
    monkeypatch.setattr(agentperf_v2, "hf_hub_download", hub)
    monkeypatch.setattr(agentperf_v2, "DagJsonlLoader", Parser)
    monkeypatch.setattr(Parser, "before_read", None)
    return hub


def downloaded(hub: MagicMock) -> list[str]:
    return [call.kwargs["filename"] for call in hub.call_args_list]


def test_find_rung_user_count_in_a_rung_gives_its_hours_requests_and_commit(
    hub: MagicMock,
) -> None:
    rung = make_loader(users=32)._find_rung()

    assert (rung.revision, rung.point, rung.hours, rung.requests) == (COMMIT, 32, 21.3, 5518)  # fmt: skip


@pytest.mark.parametrize(
    ("users", "point", "hours", "requests"),
    [
        pytest.param(2, 4, 11.3, 2855, id="between-two-points-of-one-rung"),
        pytest.param(12, 16, 21.3, 5518, id="between-two-rungs-replays-the-next-one-up"),
        pytest.param(20, 32, 21.3, 5518, id="between-the-points-of-the-last-rung"),
    ],
)  # fmt: skip
def test_find_rung_user_count_between_points_replays_the_rung_of_the_next_point_up(
    hub: MagicMock, users: int, point: int, hours: float, requests: int
) -> None:
    # That rung was sized for more users, so each user's slice is longer than the dataset meant, never shorter.
    rung = make_loader(users=users)._find_rung()

    assert (rung.point, rung.hours, rung.requests) == (point, hours, requests)


def test_find_rung_user_count_above_the_largest_point_is_refused_with_that_point(
    hub: MagicMock,
) -> None:
    with pytest.raises(DatasetLoaderError, match="33 users is above 32"):
        make_loader(users=33)._find_rung()


def test_find_rung_rungs_json_with_no_rungs_is_refused_with_its_name(
    hub: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(hub.snapshot, monkeypatch, {RUNGS_FILE: orjson.dumps({"rungs": []})})

    with pytest.raises(DatasetLoaderError, match="rungs.json"):
        make_loader(users=4)._find_rung()


def test_find_rung_file_other_than_sets_is_refused_under_the_loop_scenario(
    hub: MagicMock,
) -> None:
    # Its loop would follow the scenario's own rules, not a rung, and still read as a valid submission.
    with pytest.raises(DatasetLoaderError, match="--hf-subset some-model/sets"):
        make_loader(users=16, subset="some-model/public")._find_rung()

    hub.assert_not_called()


@pytest.mark.parametrize("listed", [param(True, id="listed-in-the-manifest"), param(False, id="not-listed")])  # fmt: skip
def test_find_rung_dataset_without_rungs_json_is_refused_under_the_loop_scenario(
    hub: MagicMock, monkeypatch: pytest.MonkeyPatch, listed: bool
) -> None:
    if not listed:
        publish(hub.snapshot, monkeypatch, {SESSIONS_FILE: SESSIONS})
    (hub.snapshot / RUNGS_FILE).unlink()

    with pytest.raises(DatasetLoaderError, match="has no some-model/rungs.json"):
        make_loader(users=16)._find_rung()


def test_find_rung_run_with_no_loop_scenario_looks_for_no_rung(hub: MagicMock) -> None:
    # Any user count loads, and nothing claims a rung the run does not replay.
    assert make_loader(users=12, scenario=None)._find_rung() is None
    hub.assert_not_called()


def test_find_rung_rungs_json_of_another_shape_is_refused_with_its_name(
    hub: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(hub.snapshot, monkeypatch, {RUNGS_FILE: orjson.dumps({"sets": []})})

    with pytest.raises(DatasetLoaderError, match="is not a list of rungs"):
        make_loader(users=16)._find_rung()


def test_find_rung_offline_without_rungs_json_in_the_cache_is_refused(
    hub: MagicMock,
) -> None:
    hub.offline = {RUNGS_FILE}

    with pytest.raises(DatasetLoaderError, match="hf download"):
        make_loader(users=16)._find_rung()


def test_find_rung_takes_the_user_count_of_the_first_profiling_phase(
    hub: MagicMock,
) -> None:
    loader = make_loader(users=4)
    loader.run.cfg.get_profiling_phases.return_value.append(MagicMock(concurrency=32))

    assert loader._find_rung().point == 4


def test_find_rung_reads_the_rungs_of_the_dataset_revision_the_client_replays(
    hub: MagicMock,
) -> None:
    make_loader(users=16)._find_rung()

    assert {call.kwargs["revision"] for call in hub.call_args_list} == {agentperf_v2.DATASET_REVISION}  # fmt: skip


async def test_load_dataset_downloads_the_sessions_of_the_dataset_revision_the_client_replays(
    hub: MagicMock,
) -> None:
    # A run with no loop scenario looks for no rung, and still takes the sessions of that revision.
    loader = make_loader(users=16, scenario=None)

    await loader.load_dataset()

    assert downloaded(hub) == [MANIFEST_FILE, SESSIONS_FILE]
    assert {call.kwargs["revision"] for call in hub.call_args_list} == {agentperf_v2.DATASET_REVISION}  # fmt: skip
    assert loader.source.rung_point is None
    assert loader.source.rungs_sha256 is None


def test_find_rung_offline_message_names_the_revision_to_download(
    hub: MagicMock,
) -> None:
    hub.offline = {RUNGS_FILE}

    with pytest.raises(DatasetLoaderError, match=f"--revision {agentperf_v2.DATASET_REVISION}"):  # fmt: skip
        make_loader(users=16)._find_rung()


async def test_load_dataset_records_the_hash_of_the_bytes_read_and_the_point_replayed(
    hub: MagicMock,
) -> None:
    # 12 users replay the rung of the next point up, 16.
    loader = make_loader(users=12)

    await loader.load_dataset()

    assert loader.source.file == SESSIONS_FILE
    assert loader.source.hf_revision == COMMIT
    assert loader.source.file_sha256 == sha256(SESSIONS)
    assert loader.source.rungs_sha256 == sha256(orjson.dumps(RUNGS))
    assert (loader.source.rung_point, loader.source.rung_hours, loader.source.rung_requests) == (16, 21.3, 5518)  # fmt: skip


async def test_load_dataset_reads_the_manifest_once(hub: MagicMock) -> None:
    await make_loader(users=16).load_dataset()

    assert downloaded(hub) == [MANIFEST_FILE, RUNGS_FILE, SESSIONS_FILE]


@pytest.mark.parametrize(
    "file",
    [
        param(SESSIONS_FILE, id="sessions"),
        param(RUNGS_FILE, id="rungs"),
    ],
)  # fmt: skip
async def test_load_dataset_file_edited_in_the_cache_is_refused_with_the_command_to_download_it_again(
    hub: MagicMock, file: str
) -> None:
    # Same size, other bytes: the Hugging Face cache hands back a file of a commit without checking it.
    path = hub.snapshot / file
    data = path.read_bytes()
    path.write_bytes(data[:-2] + (b"0" if data[-2:-1] != b"0" else b"1") + data[-1:])

    with pytest.raises(DatasetLoaderError, match="SHA-256") as error:
        await make_loader(users=16).load_dataset()

    assert f"Delete {path} and download it again: hf download org/dataset {file} --repo-type dataset --revision {COMMIT} --force-download" in str(error.value)  # fmt: skip


async def test_load_dataset_sessions_changed_after_the_check_are_refused(
    hub: MagicMock,
) -> None:
    # What counts is the bytes the parser read, not the bytes hashed before it.
    Parser.before_read = lambda path: path.write_bytes(SESSIONS.replace(b"s1", b"s2"))
    loader = make_loader(users=16)

    with pytest.raises(DatasetLoaderError, match=f"{SESSIONS_FILE} .*SHA-256"):
        await loader.load_dataset()

    assert loader.source is None


async def test_load_dataset_file_of_another_size_than_the_manifest_gives_is_refused(
    hub: MagicMock,
) -> None:
    with (hub.snapshot / SESSIONS_FILE).open("ab") as f:
        f.write(b"\n")

    with pytest.raises(DatasetLoaderError, match=f"{SESSIONS_FILE} .* size is {len(SESSIONS) + 1} bytes"):  # fmt: skip
        await make_loader(users=16).load_dataset()


async def test_load_dataset_manifest_edited_in_the_cache_is_refused(
    hub: MagicMock,
) -> None:
    # Listing an edited file's new hash in the manifest does not make the file pass.
    manifest_path = hub.snapshot / MANIFEST_FILE
    manifest = orjson.loads(manifest_path.read_bytes())
    manifest["files"][SESSIONS_FILE]["sha256"] = "0" * 64
    manifest_path.write_bytes(orjson.dumps(manifest))

    with pytest.raises(DatasetLoaderError, match=f"{MANIFEST_FILE} .*--force-download"):  # fmt: skip
        await make_loader(users=16).load_dataset()


async def test_load_dataset_file_the_manifest_does_not_list_is_refused_before_it_is_downloaded(
    hub: MagicMock,
) -> None:
    (hub.snapshot / "some-model" / "other.dag.jsonl").write_bytes(SESSIONS)

    with pytest.raises(DatasetLoaderError, match="does not list some-model/other.dag.jsonl.*the dataset has: some-model/sets"):  # fmt: skip
        await make_loader(
            users=16, subset="some-model/other", scenario=None
        ).load_dataset()

    assert downloaded(hub) == [MANIFEST_FILE]


async def test_load_dataset_offline_without_the_manifest_in_the_cache_names_it_in_the_command(
    hub: MagicMock,
) -> None:
    hub.offline = {MANIFEST_FILE}

    with pytest.raises(DatasetLoaderError, match=f"{SESSIONS_FILE} {RUNGS_FILE} {MANIFEST_FILE} --repo-type dataset"):  # fmt: skip
        await make_loader(users=16).load_dataset()
