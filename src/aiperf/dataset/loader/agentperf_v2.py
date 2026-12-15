# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentPerf v2 datasets, downloaded from Hugging Face and loaded as dag_jsonl."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import orjson
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation
from aiperf.common.models.dataset_models import DatasetSource
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader
from aiperf.dataset.mmap_cache import hash_file_bytes
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

_logger = AIPerfLogger(__name__)

DATASET_REVISION = "462a8ffbe2ea37475d03d40774e1b32b6cf364a6"
"""The commit of the dataset repo this client replays. The run checks' levels were set on its sessions, and two
versions of the dataset do not give results that compare, so a newer one comes with a newer client."""

DATASET_MANIFEST_SHA256 = (
    "12a53c8567943941ba6a9bd0543436b8e66dfbce18dbc37320500ee7d6536882"
)
"""SHA-256 of manifest.json at ``DATASET_REVISION``. The manifest gives the SHA-256 and size of each file of the
dataset, and the client checks every file it reads against it."""

MANIFEST_FILE = "manifest.json"


class Rung(NamedTuple):
    """The rung a run's user count replays, from rungs.json."""

    revision: str
    """The repo commit rungs.json came from."""
    rungs_sha256: str
    """SHA-256 of rungs.json."""
    point: int
    """The point of rungs.json whose rung is replayed: the lowest one at or above the user count."""
    hours: float
    """The rung's loop length in hours."""
    requests: int
    """The rung's number of requests."""


class AgentPerfV2Loader:
    """Downloads ``<hf_subset>.dag.jsonl`` from a dataset repo and loads it.

    ``hf_subset`` names one model's file, such as ``kimi-k3.1-pro/sets``. Sessions
    are joined end to end by their turn timestamps, which the ``agentperf-v2``
    scenario reads to space lanes along the loop.
    """

    tag: ClassVar[str] = "AgentPerfV2"

    def __init__(
        self,
        *,
        run: BenchmarkRun | None = None,
        hf_dataset_name: str,
        hf_subset: str | None = None,
        **_: Any,
    ) -> None:
        if hf_subset is None:
            raise DatasetLoaderError(
                "AgentPerf v2 needs --hf-subset <model>/sets, for example "
                "kimi-k3.1-pro/sets."
            )
        self.run = run
        self.hf_dataset_name = hf_dataset_name
        self.filename = f"{hf_subset}.dag.jsonl"
        self.source: DatasetSource | None = None
        self._dag: DagJsonlLoader | None = None
        self._manifest_files: dict[str, Any] | None = None

    @classmethod
    def get_preferred_sampling_strategy(cls) -> DatasetSamplingStrategy:
        return DatasetSamplingStrategy.SEQUENTIAL

    def _users(self) -> int | None:
        """The run's user count, when it has a single one."""
        phases = self.run.cfg.get_profiling_phases() if self.run is not None else []
        # The first profiling phase, as the replay itself takes its user count from.
        users = getattr(phases[0], "concurrency", None) if phases else None
        return users if isinstance(users, int) else None

    def _loop_scenario(self) -> str | None:
        """The run's scenario when it replays a loop of the dataset, which is what a rung sets the length of."""
        from aiperf.common.scenario.registry import SCENARIOS

        name = getattr(self.run.cfg, "scenario", None) if self.run is not None else None
        scenario = SCENARIOS.get(name or "")
        return name if scenario is not None and scenario.loop is not None else None

    def _not_cached(self, missing: str) -> str:
        """What to say when a file is not in the local cache and the Hub cannot be reached."""
        rungs_file = Path(self.filename).with_name("rungs.json").as_posix()
        return (
            f"{missing} is not in the local Hugging Face cache and the Hub cannot be reached. Download the sessions, "
            f"their rungs and the dataset's manifest first, into the cache: hf download {self.hf_dataset_name} "
            f"{self.filename} {rungs_file} {MANIFEST_FILE} --repo-type dataset --revision {DATASET_REVISION}"
        )

    def _changed(
        self, *, filename: str, path: Path, what: str, found: object, listed: object
    ) -> DatasetLoaderError:
        """The error for a file in the local cache that is not the one the dataset revision holds."""
        # A forced download rewrites the cache's copy of the file, but not a snapshot entry that is a plain file
        # rather than a link to it, so the entry goes first.
        return DatasetLoaderError(
            f"{filename} in the local Hugging Face cache is not the file of revision {DATASET_REVISION} of "
            f"{self.hf_dataset_name}: its {what} is {found}, and the dataset's {MANIFEST_FILE} gives {listed}. "
            f"Delete {path} and download it again: hf download {self.hf_dataset_name} {filename} --repo-type dataset "
            f"--revision {DATASET_REVISION} --force-download"
        )

    def _download(self, filename: str) -> Path:
        """Download a file of the dataset revision into the Hugging Face cache, or find it there when offline."""
        try:
            return Path(
                hf_hub_download(
                    repo_id=self.hf_dataset_name,
                    filename=filename,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                )
            )
        except LocalEntryNotFoundError as e:
            # Offline, a missing file must not pass for one the dataset does not have.
            raise DatasetLoaderError(self._not_cached(filename)) from e

    def _manifest(self) -> dict[str, Any]:
        """The files of the dataset revision, by path, each with its ``sha256`` and ``bytes``, from manifest.json.

        Read once, and parsed from the bytes that were hashed. Raises DatasetLoaderError when manifest.json is
        not the one of ``DATASET_REVISION``.
        """
        if self._manifest_files is None:
            path = self._download(MANIFEST_FILE)
            data = path.read_bytes()
            sha256 = hashlib.sha256(data).hexdigest()
            if sha256 != DATASET_MANIFEST_SHA256:
                raise self._changed(
                    filename=MANIFEST_FILE,
                    path=path,
                    what="SHA-256",
                    found=sha256,
                    listed=DATASET_MANIFEST_SHA256,
                )
            self._manifest_files = orjson.loads(data)["files"]
        return self._manifest_files

    def _listed(self, filename: str) -> dict[str, Any]:
        """The manifest's entry for a file of the dataset revision.

        Raises DatasetLoaderError when the manifest does not list the file. Downloading it again cannot help then,
        as the manifest of the revision is fixed, so the message names the files it does list.
        """
        listed = self._manifest().get(filename)
        if listed is None:
            subsets = sorted(
                name.removesuffix(".dag.jsonl")
                for name in self._manifest()
                if name.endswith("/sets.dag.jsonl")
            )
            raise DatasetLoaderError(
                f"The {MANIFEST_FILE} of revision {DATASET_REVISION} of {self.hf_dataset_name} does not list "
                f"{filename}, so aiperf cannot check it. Pass an --hf-subset the dataset has: {', '.join(subsets)}."
            )
        return listed

    def _check(self, filename: str, path: Path, size: int, sha256: str) -> None:
        """Raise DatasetLoaderError when a file's size or SHA-256 is not the one the dataset's manifest gives."""
        listed = self._listed(filename)
        if size != listed["bytes"]:
            raise self._changed(
                filename=filename,
                path=path,
                what="size",
                found=f"{size} bytes",
                listed=f"{listed['bytes']} bytes",
            )
        if sha256 != listed["sha256"]:
            raise self._changed(
                filename=filename,
                path=path,
                what="SHA-256",
                found=sha256,
                listed=listed["sha256"],
            )

    def _read_checked(self, filename: str) -> tuple[Path, bytes]:
        """Download a small file of the dataset revision and check it against the dataset's manifest.

        The Hugging Face cache hands back a file of a commit without checking it, so a file edited in the cache
        would load as the published one. The bytes returned are the ones checked.

        Returns the file's path and its bytes.
        """
        self._listed(filename)
        path = self._download(filename)
        data = path.read_bytes()
        self._check(filename, path, len(data), hashlib.sha256(data).hexdigest())
        return path, data

    def _download_checked(self, filename: str) -> tuple[Path, str]:
        """Download the sessions file of the dataset revision and check it against the dataset's manifest.

        This check gives a clear error before the file is parsed. The parser hashes the bytes it reads too, which
        ``load_dataset`` checks again, so a file changed in between does not load.

        Returns the file's path and the SHA-256 of its bytes.
        """
        self._listed(filename)
        path = self._download(filename)
        sha256 = hash_file_bytes(path)
        self._check(filename, path, path.stat().st_size, sha256)
        return path, sha256

    def _find_rung(self) -> Rung | None:
        """Read rungs.json beside a ``sets`` file and find the rung this run's user count replays.

        That is the rung of the lowest point at or above the user count: 2 users replay the rung of 4.

        None for a run whose scenario replays no loop, or that has no single user count.

        Raises:
            DatasetLoaderError: the user count is above the dataset's largest point; or, under a scenario that
                replays a loop, the file is not a ``sets`` file or the dataset has no rungs.json. Such a run would
                replay another loop than the rung, and still read as a valid submission. Also when rungs.json is
                not the file the dataset's manifest lists.
        """
        users = self._users()
        loop_scenario = self._loop_scenario()
        subset = Path(self.filename)
        if loop_scenario is None or users is None:
            return None
        if subset.name != "sets.dag.jsonl":
            raise DatasetLoaderError(
                f"Scenario {loop_scenario!r} replays a rung of a model's sets file, and {self.filename} has none. "
                f"Pass --hf-subset {subset.parent.as_posix()}/sets."
            )
        rungs_file = subset.with_name("rungs.json").as_posix()
        no_rungs = f"{self.hf_dataset_name} has no {rungs_file}, so scenario {loop_scenario!r} has no rung to replay."
        if rungs_file not in self._manifest():
            raise DatasetLoaderError(no_rungs)
        try:
            path, data = self._read_checked(rungs_file)
        except EntryNotFoundError as e:
            raise DatasetLoaderError(no_rungs) from e
        rungs_sha256 = hashlib.sha256(data).hexdigest()
        try:
            rungs = orjson.loads(data)["rungs"]
            by_point = sorted(
                ((point, rung) for rung in rungs for point in rung["points"]),
                key=lambda listed: listed[0],
            )
            largest = by_point[-1][0]
            # A count between two points replays the next point's rung: sized for more users, so no slice is shorter.
            for point, rung in by_point:
                if users <= point:
                    commit = _cache_revision(path, rungs_file)
                    return Rung(
                        commit, rungs_sha256, point, rung["hours"], rung["requests"]
                    )
        except (IndexError, KeyError, TypeError, orjson.JSONDecodeError) as e:
            raise DatasetLoaderError(
                f"{rungs_file} of {self.hf_dataset_name} is not a list of rungs with points, hours and requests: "
                f"{e!r}"
            ) from e
        raise DatasetLoaderError(
            f"{users} users is above {largest}, the largest point of {rungs_file}. Pass --concurrency {largest} or "
            f"lower."
        )

    async def load_dataset(self) -> dict[str, list[Conversation]]:
        """Side effects: downloads the files into the Hugging Face cache, checks them and sets ``source``.

        Raises:
            DatasetLoaderError: a file is not the one the dataset's manifest lists, or cannot be had.
        """
        rung = await asyncio.to_thread(self._find_rung)
        # Hashing the sessions file reads all of it, which takes seconds.
        path, file_sha256 = await asyncio.to_thread(
            self._download_checked, self.filename
        )
        self._dag = DagJsonlLoader(filename=str(path), run=self.run)
        data = await asyncio.to_thread(self._dag.load_dataset)
        # The file may have changed after it was checked: what counts is the bytes the parser read.
        if self._dag.file_sha256 != file_sha256:
            raise self._changed(
                filename=self.filename,
                path=path,
                what="SHA-256",
                found=self._dag.file_sha256,
                listed=file_sha256,
            )
        self.source = DatasetSource(
            file=self.filename,
            hf_revision=_cache_revision(path, self.filename),
            file_sha256=file_sha256,
            rungs_sha256=rung.rungs_sha256 if rung else None,
            rung_point=rung.point if rung else None,
            rung_hours=rung.hours if rung else None,
            rung_requests=rung.requests if rung else None,
        )
        return data

    async def convert_to_conversations(
        self, data: dict[str, list[Conversation]]
    ) -> list[Conversation]:
        return self._dag.convert_to_conversations(data)


def _cache_revision(path: Path, filename: str) -> str:
    """The repo commit of a file in the Hugging Face cache, which keeps it at snapshots/<commit>/<filename>."""
    return path.parents[len(Path(filename).parts) - 1].name
