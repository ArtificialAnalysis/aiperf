# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import MagicMock

import orjson
import pytest

from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.plugin.enums import StreamExporterType
from aiperf.records.records_manager import RecordsManager

S = 1_000_000_000
REPLY = {
    "metadata": {
        "benchmark_phase": "profiling",
        "lane": 0,
        "outside_slice": False,
        "request_start_ns": 10 * S,
        "request_end_ns": 12 * S,
    },
    "metrics": {
        "time_to_first_token": {"value": 500.0, "unit": "ms"},
        "output_sequence_length": {"value": 100, "unit": "tokens"},
    },
}


def make_manager(tmp_path: Path, writer: MagicMock | None) -> MagicMock:
    """A records manager at the end of a loop run, with a per-request file of one reply on disk."""
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes(orjson.dumps(REPLY) + b"\n")
    manager = MagicMock()
    manager.loop_run = LoopRun(
        lanes=1,
        window=MeasuringWindow(start_ns=0, end_ns=100 * S, ended_by="slices"),
    )
    manager.run.cfg.artifacts.profile_export_jsonl_file = requests_file
    manager._stream_exporters = (
        {} if writer is None else {StreamExporterType.RECORD_EXPORT: writer}
    )
    return manager


@pytest.mark.asyncio
async def test_score_run_reads_the_file_the_run_wrote(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=False))

    score = await RecordsManager._score_run(manager)

    assert score.pooled_speed.slice_requests.requests == 1


@pytest.mark.asyncio
async def test_score_run_file_left_by_an_earlier_run_is_not_read(
    tmp_path: Path,
) -> None:
    # This run writes no per-request file; the one on disk is another run's.
    manager = make_manager(tmp_path, writer=None)

    assert await RecordsManager._score_run(manager) is None


@pytest.mark.asyncio
async def test_score_run_file_that_lost_records_to_a_failed_write_is_not_scored(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=True))

    assert await RecordsManager._score_run(manager) is None


@pytest.mark.asyncio
async def test_score_run_run_in_which_no_request_ended_is_scored_on_no_requests(
    tmp_path: Path,
) -> None:
    # The writer was given no row, and removed its empty file as it closed.
    writer = MagicMock(write_failed=False, lines_written=0)
    manager = make_manager(tmp_path, writer=writer)
    (tmp_path / "profile_export.jsonl").unlink()

    score = await RecordsManager._score_run(manager)

    assert score.pooled_speed.slice_requests.requests == 0


@pytest.mark.asyncio
async def test_score_run_file_that_is_gone_though_rows_were_written_is_not_scored(
    tmp_path: Path,
) -> None:
    writer = MagicMock(write_failed=False, lines_written=1)
    manager = make_manager(tmp_path, writer=writer)
    (tmp_path / "profile_export.jsonl").unlink()

    assert await RecordsManager._score_run(manager) is None
