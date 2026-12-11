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
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation
from aiperf.common.models.dataset_models import DatasetSource
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

_logger = AIPerfLogger(__name__)


class AgentPerfV2Loader:
    """Downloads ``<hf_subset>.dag.jsonl`` from a dataset repo and loads it.

    ``hf_subset`` names one model and side, such as ``glm-5.3-flash/public``. Sessions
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
                "AgentPerf v2 needs --hf-subset <model>/<side>, for example "
                "glm-5.3-flash/public."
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

    def _find_rung(self) -> tuple[str, float, int] | None:
        """Read rungs.json beside a ``sets`` file and find the rung this run's user count replays.

        Returns the repo commit rungs.json came from, the rung's loop length in hours and its number of requests.
        None for any other file, a dataset with no rungs.json, or a run with no single user count.

        Raises:
            DatasetLoaderError: the user count is not one of the dataset's points.
        """
        users = self._users()
        subset = Path(self.filename)
        if subset.name != "sets.dag.jsonl" or users is None:
            return None
        rungs_file = subset.with_name("rungs.json").as_posix()
        try:
            path = Path(
                hf_hub_download(
                    repo_id=self.hf_dataset_name,
                    filename=rungs_file,
                    repo_type="dataset",
                )
            )
        except RemoteEntryNotFoundError:
            _logger.warning(
                f"{self.hf_dataset_name} has no {rungs_file}, so the loop follows the scenario's own rules."
            )
            return None
        except LocalEntryNotFoundError as e:
            # Offline, a missing rungs.json must not pass for a dataset that has none: that replays another rung.
            raise DatasetLoaderError(
                f"{rungs_file} is not in the local Hugging Face cache and the Hub cannot be reached. Download it "
                f"first: hf download {self.hf_dataset_name} {rungs_file} --repo-type dataset"
            ) from e
        rungs = orjson.loads(path.read_bytes())["rungs"]
        for rung in rungs:
            if users in rung["points"]:
                commit = _cache_revision(path, rungs_file)
                return commit, rung["hours"], rung["requests"]
        points = ", ".join(
            str(p) for p in sorted(p for r in rungs for p in r["points"])
        )
        raise DatasetLoaderError(
            f"{users} users is not a point of {rungs_file}. Pass --concurrency with one of its points: {points}."
        )

    async def load_dataset(self) -> dict[str, list[Conversation]]:
        """Side effects: downloads the file into the Hugging Face cache and sets ``source``."""
        rung = await asyncio.to_thread(self._find_rung)
        path = Path(
            await asyncio.to_thread(
                hf_hub_download,
                repo_id=self.hf_dataset_name,
                filename=self.filename,
                repo_type="dataset",
                # The sessions must come from the commit the rungs were read from.
                revision=rung[0] if rung else None,
            )
        )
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
