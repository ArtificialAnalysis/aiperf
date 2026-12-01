# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.config.dataset.config import FileDataset, PublicDataset
from aiperf.plugin import plugins

if TYPE_CHECKING:
    from aiperf.config.config import BenchmarkConfig


def public_dataset_provenance(cfg: BenchmarkConfig) -> dict[str, object] | None:
    """Return stable source metadata for the configured public dataset.

    Returns None unless the run's resolved dataset is a public dataset.
    """
    dataset = cfg.get_default_dataset()
    if not isinstance(dataset, PublicDataset):
        return None

    loader = str(dataset.dataset)
    loader_metadata = plugins.get_public_dataset_loader_metadata(loader)
    hf_dataset_name = dataset.hf_weka_dataset or loader_metadata.hf_dataset_name
    hf_subset = (
        dataset.hf_subset
        if dataset.hf_subset is not None
        else loader_metadata.hf_subset
    )

    provenance: dict[str, object] = {
        "source_type": "public_dataset",
        "loader": loader,
    }
    if hf_dataset_name is not None:
        provenance.update(
            {
                "hf_dataset_name": hf_dataset_name,
                "hf_split": loader_metadata.hf_split,
            }
        )
    if hf_subset is not None:
        provenance["hf_subset"] = hf_subset
    if dataset.revision is not None:
        provenance["hf_revision"] = dataset.revision
    if dataset.sha256 is not None:
        provenance["sha256"] = dataset.sha256
    if dataset.entries_explicit:
        provenance["num_dataset_entries"] = dataset.entries
    return provenance


def verify_file_sha256(path: Path, expected: str) -> None:
    """Raise ``DatasetLoaderError`` unless the bytes of ``path`` hash to ``expected``."""
    from aiperf.dataset.mmap_cache import hash_file_bytes

    if not path.is_file():
        raise DatasetLoaderError(
            f"Dataset sha256 is pinned, but '{path}' is not a single file."
        )
    actual = hash_file_bytes(path)
    if actual != expected:
        raise DatasetLoaderError(
            f"Dataset file '{path}' has sha256 {actual}, but the config pins "
            f"{expected}. The file differs from the pinned dataset."
        )


_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def unpinned_datasets(cfg: BenchmarkConfig) -> list[str]:
    """Return the names of public and file datasets whose content is not pinned.

    A public dataset is pinned by a 40-hex commit ``revision`` plus ``sha256``,
    a file dataset by ``sha256``; a branch or tag can move. Other dataset kinds
    carry no external content and are not listed.
    """
    unpinned = []
    for dataset in cfg.datasets:
        if isinstance(dataset, PublicDataset):
            pinned = dataset.sha256 is not None and (
                dataset.revision is not None
                and _COMMIT_SHA.fullmatch(dataset.revision) is not None
            )
        elif isinstance(dataset, FileDataset):
            pinned = dataset.sha256 is not None or dataset.path is None
        else:
            continue
        if not pinned:
            unpinned.append(dataset.name)
    return unpinned
