# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for pinning dataset content by revision and sha256."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from pytest import param

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.config.dataset import FileDataset
from aiperf.config.final_config import resolve_run_offline
from aiperf.config.flags import CLIConfig
from aiperf.dataset.composer.public import PublicDatasetComposer
from aiperf.dataset.loader.agentperf_v2 import AgentPerfV2Loader
from aiperf.dataset.loader.sharegpt import ShareGPTLoader
from aiperf.dataset.provenance import unpinned_datasets, verify_file_sha256
from aiperf.plugin.enums import PublicDatasetType

DAG_LINE = b'{"session_id": "s1", "turns": [{"messages": [{"role": "user", "content": "hi"}]}]}\n'
OTHER_SHA256 = "0" * 64


@pytest.fixture
def dag_file(tmp_path: Path) -> Path:
    path = tmp_path / "subset.dag.jsonl"
    path.write_bytes(DAG_LINE)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(tmp_path: Path, dataset: dict[str, Any]):
    config = {
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "benchmark": {
            "model": "m",
            "endpoint": {"url": "http://localhost:8000"},
            "dataset": dataset,
            "tokenizer": {"name": "builtin"},
            "profiling": {"type": "concurrency", "concurrency": 1, "requests": 1},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return resolve_run_offline(CLIConfig(config_file=path))


def test_verify_file_sha256_matching_bytes_passes(dag_file: Path) -> None:
    verify_file_sha256(dag_file, _sha256(dag_file))


def test_verify_file_sha256_mismatch_raises(dag_file: Path) -> None:
    with pytest.raises(DatasetLoaderError, match="differs from the pinned dataset"):
        verify_file_sha256(dag_file, OTHER_SHA256)


def test_verify_file_sha256_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoaderError, match="not a single file"):
        verify_file_sha256(tmp_path, OTHER_SHA256)


def test_file_dataset_sha256_mismatch_fails_resolution(
    tmp_path: Path, dag_file: Path
) -> None:
    dataset = {
        "type": "file",
        "path": str(dag_file),
        "format": "dag_jsonl",
        "sha256": OTHER_SHA256,
    }
    with pytest.raises(DatasetLoaderError, match="differs from the pinned dataset"):
        _resolve(tmp_path, dataset)


def test_file_dataset_sha256_match_resolves(tmp_path: Path, dag_file: Path) -> None:
    dataset = {
        "type": "file",
        "path": str(dag_file),
        "format": "dag_jsonl",
        "sha256": _sha256(dag_file),
    }
    run = _resolve(tmp_path, dataset)
    assert run.resolved.dataset_file_paths["default"] == dag_file.resolve()


@pytest.mark.parametrize("sha256", ["ABC", "g" * 64, "a" * 63])
def test_dataset_sha256_rejects_non_hex_digest(sha256: str) -> None:
    with pytest.raises(ValidationError, match="sha256"):
        FileDataset(name="d", type="file", path=Path("x.jsonl"), sha256=sha256)


def test_file_dataset_sha256_with_inline_records_raises() -> None:
    with pytest.raises(ValidationError, match="inline `records:`"):
        FileDataset(
            name="d", type="file", records=[{"text": "hi"}], sha256=OTHER_SHA256
        )


@pytest.mark.asyncio
async def test_agentperf_v2_loader_downloads_pinned_revision(dag_file: Path) -> None:
    loader = AgentPerfV2Loader(
        hf_dataset_name="org/repo",
        hf_subset="model/public",
        revision="0123abc",
        sha256=_sha256(dag_file),
    )
    with patch(
        "aiperf.dataset.loader.agentperf_v2.hf_hub_download",
        return_value=str(dag_file),
    ) as download:
        data = await loader.load_dataset()

    assert download.call_args.kwargs["revision"] == "0123abc"
    assert list(data) == ["s1"]


@pytest.mark.asyncio
async def test_agentperf_v2_loader_sha256_mismatch_raises(dag_file: Path) -> None:
    loader = AgentPerfV2Loader(
        hf_dataset_name="org/repo", hf_subset="model/public", sha256=OTHER_SHA256
    )
    with (
        patch(
            "aiperf.dataset.loader.agentperf_v2.hf_hub_download",
            return_value=str(dag_file),
        ),
        pytest.raises(DatasetLoaderError, match="differs from the pinned dataset"),
    ):
        await loader.load_dataset()


def test_public_composer_forwards_pins_to_agentperf_v2_loader(tmp_path: Path) -> None:
    run = _resolve(
        tmp_path,
        {
            "type": "public",
            "dataset": "agentperf_v2",
            "hfSubset": "model/public",
            "revision": "0123abc",
            "sha256": OTHER_SHA256,
        },
    )
    composer = PublicDatasetComposer(run=run, tokenizer=None)

    kwargs = composer._build_loader_kwargs(
        PublicDatasetType.AGENTPERF_V2, AgentPerfV2Loader
    )

    assert kwargs["revision"] == "0123abc"
    assert kwargs["sha256"] == OTHER_SHA256


def test_public_composer_rejects_pin_for_unsupported_loader(tmp_path: Path) -> None:
    run = _resolve(
        tmp_path, {"type": "public", "dataset": "sharegpt", "revision": "0123abc"}
    )
    composer = PublicDatasetComposer(run=run, tokenizer=None)

    with pytest.raises(ValueError, match="does not support a pinned dataset"):
        composer._build_loader_kwargs(PublicDatasetType.SHAREGPT, ShareGPTLoader)


COMMIT = "0123456789abcdef0123456789abcdef01234567"
PUBLIC = {"type": "public", "dataset": "agentperf_v2"}


@pytest.mark.parametrize(
    "dataset, unpinned",
    [
        param({**PUBLIC, "revision": COMMIT, "sha256": OTHER_SHA256}, False, id="public_commit_and_sha256"),
        param({**PUBLIC, "revision": "main", "sha256": OTHER_SHA256}, True, id="public_branch"),
        param({**PUBLIC, "revision": COMMIT[:12], "sha256": OTHER_SHA256}, True, id="public_short_sha"),
        param({**PUBLIC, "revision": COMMIT}, True, id="public_no_sha256"),
        param(PUBLIC, True, id="public_unpinned"),
    ],
)  # fmt: skip
def test_unpinned_datasets_public_dataset(
    tmp_path: Path, dataset: dict[str, Any], unpinned: bool
) -> None:
    run = _resolve(tmp_path, dataset)
    assert unpinned_datasets(run.cfg) == (["default"] if unpinned else [])


def test_unpinned_datasets_file_dataset(tmp_path: Path, dag_file: Path) -> None:
    dataset = {"type": "file", "path": str(dag_file), "format": "dag_jsonl"}
    pinned = _resolve(tmp_path, {**dataset, "sha256": _sha256(dag_file)})
    unpinned = _resolve(tmp_path, dataset)

    assert unpinned_datasets(pinned.cfg) == []
    assert unpinned_datasets(unpinned.cfg) == ["default"]
