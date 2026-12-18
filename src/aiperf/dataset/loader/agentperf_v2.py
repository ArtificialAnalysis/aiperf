# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentPerf v2 datasets, downloaded from Hugging Face and loaded as dag_jsonl."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from huggingface_hub import hf_hub_download

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation
from aiperf.common.models.dataset_models import DatasetSource
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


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

    async def load_dataset(self) -> dict[str, list[Conversation]]:
        """Side effects: downloads the file into the Hugging Face cache and sets ``source``."""
        path = Path(
            await asyncio.to_thread(
                hf_hub_download,
                repo_id=self.hf_dataset_name,
                filename=self.filename,
                repo_type="dataset",
            )
        )
        # The cache keeps the file at snapshots/<commit>/<file>, a link to blobs/<sha256> for LFS files.
        blob_name = (await asyncio.to_thread(path.resolve)).name
        self.source = DatasetSource(
            file=self.filename,
            hf_revision=_cache_revision(path, self.filename),
            file_sha256=blob_name if re.fullmatch(r"[0-9a-f]{64}", blob_name) else None,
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
