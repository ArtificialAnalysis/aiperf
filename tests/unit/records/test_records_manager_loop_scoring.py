# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import MagicMock

import orjson
import pytest

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import LoopRun
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.model_settings import load_model_settings
from aiperf.plugin.enums import StreamExporterType
from aiperf.records import records_manager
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


def make_manager(
    tmp_path: Path, writer: MagicMock | None, requests_counted: int | None = 1
) -> MagicMock:
    """A records manager at the end of a loop run, with a per-request file of one reply on disk."""
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes(orjson.dumps(REPLY) + b"\n")
    manager = MagicMock()
    manager._requests_counted_at_close = requests_counted
    manager._held_to_the_runs_count = lambda score: (
        RecordsManager._held_to_the_runs_count(manager, score)
    )
    manager.loop_run = LoopRun(lanes=1)
    manager.run.cfg.server_cannot_report = []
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
async def test_score_run_file_with_every_request_the_run_counted_passes(
    tmp_path: Path,
) -> None:
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=False))

    score = await RecordsManager._score_run(manager)

    assert score.request_rows == 1
    assert "request_records" not in {check.name for check in score.checks}


@pytest.mark.asyncio
async def test_score_run_request_the_run_counted_with_no_row_fails_request_records(
    tmp_path: Path,
) -> None:
    # The run counted two requests; one never reached the file.
    manager = make_manager(
        tmp_path, writer=MagicMock(write_failed=False), requests_counted=2
    )

    score = await RecordsManager._score_run(manager)

    short = next(check for check in score.checks if check.name == "request_records")
    assert short.status == RunCheckStatus.FAIL
    assert "holds 1 profiling requests, and the run counted 2" in short.detail
    # The results carry the run's own count, not the rows read back.
    assert score.request_rows == 2


@pytest.mark.asyncio
async def test_score_run_says_why_a_run_could_not_be_graded(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=True))

    assert await RecordsManager._score_run(manager) is None
    assert "a write to the per-request file failed" in manager._not_graded_because


@pytest.mark.asyncio
async def test_score_run_file_at_fault_in_two_ways_fails_request_records_once(
    tmp_path: Path,
) -> None:
    # One request written twice after a failed flush: a repeated row, and one row more than the run counted.
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=False))
    twice = REPLY | {"metadata": REPLY["metadata"] | {"x_request_id": "request-1"}}
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes((orjson.dumps(twice) + b"\n") * 2)

    score = await RecordsManager._score_run(manager)

    records = [check for check in score.checks if check.name == "request_records"]
    assert [check.status for check in records] == [RunCheckStatus.FAIL]
    assert "1 rows repeat a request" in records[0].detail
    assert "holds 2 profiling requests, and the run counted 1" in records[0].detail


@pytest.mark.asyncio
async def test_score_run_cancelled_run_has_no_count_to_hold_its_file_to(
    tmp_path: Path,
) -> None:
    # A record can still arrive after a cancelled run's file is closed, so the two counts say nothing.
    manager = make_manager(
        tmp_path, writer=MagicMock(write_failed=False), requests_counted=None
    )

    score = await RecordsManager._score_run(manager)

    assert score.request_rows == 1
    assert "request_records" not in {check.name for check in score.checks}


@pytest.mark.asyncio
async def test_score_run_run_in_which_no_request_ended_is_graded_on_no_requests(
    tmp_path: Path,
) -> None:
    # The writer was given no row, and removed its empty file as it closed.
    writer = MagicMock(write_failed=False, lines_written=0)
    manager = make_manager(tmp_path, writer=writer, requests_counted=0)
    (tmp_path / "profile_export.jsonl").unlink()

    score = await RecordsManager._score_run(manager)

    assert score.request_rows == 0
    assert "request_records" not in {check.name for check in score.checks}
    assert {check.status for check in score.checks} == {RunCheckStatus.NOT_APPLICABLE}


@pytest.mark.asyncio
async def test_score_run_file_that_is_gone_though_rows_were_written_is_not_scored(
    tmp_path: Path,
) -> None:
    writer = MagicMock(write_failed=False, lines_written=1)
    manager = make_manager(tmp_path, writer=writer)
    (tmp_path / "profile_export.jsonl").unlink()

    assert await RecordsManager._score_run(manager) is None
    assert manager._not_graded_because == "the per-request file is not there"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("declared", "status"),
    [([], RunCheckStatus.FAIL), (["reasoning_tokens"], RunCheckStatus.NOT_REPORTED)],
)
async def test_score_run_grades_by_what_the_run_declared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declared: list[str],
    status: RunCheckStatus,
) -> None:
    # The reply in the file carries no reasoning count, which this model's settings require.
    kimi = load_model_settings(AGENTPERF_V2.model_settings_dir, "kimi-k3.1-pro")
    monkeypatch.setattr(records_manager, "run_model_settings", lambda _: kimi)
    manager = make_manager(tmp_path, writer=MagicMock(write_failed=False))
    manager.run.cfg.server_cannot_report = declared

    score = await RecordsManager._score_run(manager)

    check = next(c for c in score.checks if c.name == "reasoning_share")
    assert check.status == status
