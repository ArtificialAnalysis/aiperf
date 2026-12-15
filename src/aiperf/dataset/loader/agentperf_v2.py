# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentPerf v2 datasets, downloaded from Hugging Face and loaded as dag_jsonl."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import orjson
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation
from aiperf.common.models.dataset_models import DatasetSource
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

_logger = AIPerfLogger(__name__)

DATASET_REVISION = "462a8ffbe2ea37475d03d40774e1b32b6cf364a6"
"""The commit of the dataset repo this client replays. The run checks' levels were set on its sessions, and two
versions of the dataset do not give results that compare, so a newer one comes with a newer client."""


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
            f"{missing} is not in the local Hugging Face cache and the Hub cannot be reached. Download the sessions "
            f"and their rungs first, into the cache: hf download {self.hf_dataset_name} {self.filename} "
            f"{rungs_file} --repo-type dataset --revision {DATASET_REVISION}"
        )

    def _find_rung(self) -> tuple[str, float, int] | None:
        """Read rungs.json beside a ``sets`` file and find the rung this run's user count replays.

        That is the rung of the lowest point at or above the user count: 2 users replay the rung of 4.

        Returns the repo commit rungs.json came from, the rung's loop length in hours and its number of requests.
        None for a run whose scenario replays no loop, or that has no single user count.

        Raises:
            DatasetLoaderError: the user count is above the dataset's largest point; or, under a scenario that
                replays a loop, the file is not a ``sets`` file or the dataset has no rungs.json. Such a run would
                replay another loop than the rung, and still read as a valid submission.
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
        try:
            path = Path(
                hf_hub_download(
                    repo_id=self.hf_dataset_name,
                    filename=rungs_file,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                )
            )
        except LocalEntryNotFoundError as e:
            # Offline, a missing rungs.json must not pass for a dataset that has none: that replays another rung.
            raise DatasetLoaderError(self._not_cached(rungs_file)) from e
        except EntryNotFoundError as e:
            raise DatasetLoaderError(
                f"{self.hf_dataset_name} has no {rungs_file}, so scenario {loop_scenario!r} has no rung to replay."
            ) from e
        try:
            rungs = orjson.loads(path.read_bytes())["rungs"]
            by_point = sorted(
                ((point, rung) for rung in rungs for point in rung["points"]),
                key=lambda listed: listed[0],
            )
            largest = by_point[-1][0]
            # A count between two points replays the next point's rung: sized for more users, so no slice is shorter.
            for point, rung in by_point:
                if users <= point:
                    commit = _cache_revision(path, rungs_file)
                    return commit, rung["hours"], rung["requests"]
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
        """Side effects: downloads the file into the Hugging Face cache and sets ``source``."""
        rung = await asyncio.to_thread(self._find_rung)
        try:
            path = Path(
                await asyncio.to_thread(
                    hf_hub_download,
                    repo_id=self.hf_dataset_name,
                    filename=self.filename,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                )
            )
        except LocalEntryNotFoundError as e:
            raise DatasetLoaderError(self._not_cached(self.filename)) from e
        # The cache keeps the file at snapshots/<commit>/<file>, a link to blobs/<sha256> for LFS files.
        blob_name = (await asyncio.to_thread(path.resolve)).name
        self.source = DatasetSource(
            file=self.filename,
            hf_revision=_cache_revision(path, self.filename),
            file_sha256=blob_name if re.fullmatch(r"[0-9a-f]{64}", blob_name) else None,
            rung_hours=rung[1] if rung else None,
            rung_requests=rung[2] if rung else None,
        )
        self._dag = DagJsonlLoader(filename=str(path), run=self.run)
        return await asyncio.to_thread(self._dag.load_dataset)

    async def convert_to_conversations(
        self, data: dict[str, list[Conversation]]
    ) -> list[Conversation]:
        return self._dag.convert_to_conversations(data)


def _cache_revision(path: Path, filename: str) -> str:
    """The repo commit of a file in the Hugging Face cache, which keeps it at snapshots/<commit>/<filename>."""
    return path.parents[len(Path(filename).parts) - 1].name
