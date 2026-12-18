# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the controller writes the results of a run in which no request was measured."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import param

from aiperf.common.models import ProcessRecordsResult
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.record_models import MetricResult, ProfileResults
from aiperf.common.models.run_check_models import RunStop
from aiperf.controller.system_controller import SystemController

MEASURED = [MetricResult(tag="request_latency", header="Request Latency", unit="ms")]


def results(
    records: list[MetricResult] | None = None,
    *,
    stopped_by: str | None = None,
    cancelled: bool = False,
    failed: int = 0,
    window: bool = False,
) -> ProcessRecordsResult:
    """What the records manager hands the controller at the end of a run."""
    return ProcessRecordsResult(
        results=ProfileResults(
            records=records or [],
            completed=failed,
            start_ns=0,
            end_ns=1_000_000,
            was_cancelled=cancelled,
            error_request_count=failed,
            run_stop=RunStop(reason=stopped_by, detail="Why.") if stopped_by else None,
            loop_run=LoopRun(
                lanes=16,
                window=MeasuringWindow(start_ns=0, end_ns=1_000_000, ended_by="time"),
            )
            if window
            else None,
        )
    )


# What the records manager publishes when processing the records raised: no list of records at all.
FAILED_TO_PROCESS = ProcessRecordsResult(
    results=ProfileResults(
        records=None, completed=0, start_ns=0, end_ns=0, was_cancelled=True
    )
)


@pytest.mark.parametrize(
    ("run", "interrupted", "written"),
    [
        param(results(MEASURED), False, True, id="requests-were-measured"),
        param(results(stopped_by="first_reply_cap"), False, True, id="stopped-before-any-request-was-measured"),
        param(results(cancelled=True), True, True, id="interrupted-before-any-request-was-measured"),
        # The controller cancels a run when a service it needs fails: that error is the outcome.
        param(results(cancelled=True), False, False, id="cancelled-for-a-failure-before-any-request-was-measured"),
        param(results(), False, False, id="ended-with-nothing-measured-and-no-stop"),
        # Every user passed its slice before measuring started: the hour's figures are on all traffic.
        param(results(window=True), False, True, id="measured-an-hour-with-no-request-in-a-slice"),
        param(None, True, False, id="interrupted-and-the-records-manager-sent-no-results"),
        param(FAILED_TO_PROCESS, True, False, id="interrupted-and-the-records-could-not-be-processed"),
    ],
)  # fmt: skip
def test_has_exportable_results(
    system_controller: SystemController,
    run: ProcessRecordsResult | None,
    interrupted: bool,
    written: bool,
) -> None:
    system_controller._profile_results = run
    system_controller._interrupted_at = 100.0 if interrupted else None

    assert system_controller._has_exportable_results() is written


async def export(controller: SystemController) -> MagicMock:
    """Run the controller's export step, and return the exporter manager it would have written with."""
    for printed in ("cli_command", "benchmark_duration", "exported_file_infos", "log_file_info"):  # fmt: skip
        setattr(controller, f"_print_{printed}", MagicMock())
    controller._announce_results_exported = AsyncMock()
    exporter_manager = MagicMock(
        export_data=AsyncMock(return_value=[]), export_console=AsyncMock()
    )
    with (
        patch(
            "aiperf.controller.system_controller.ExporterManager",
            return_value=exporter_manager,
        ),
        patch("aiperf.controller.system_controller.Console", return_value=MagicMock(width=120)),
    ):  # fmt: skip
        await controller._print_post_benchmark_info_and_metrics()
    return exporter_manager


def exit_errors(controller: SystemController) -> list[str]:
    return [error.error_details.message for error in controller._exit_errors]


async def test_interrupted_run_with_nothing_measured_is_written_and_exits_as_any_interrupted_run(
    system_controller: SystemController,
) -> None:
    system_controller._profile_results = results(cancelled=True)
    system_controller._interrupted_at = 100.0

    exporter_manager = await export(system_controller)

    exporter_manager.export_data.assert_awaited_once()
    # Whether an error was added used to turn on whether any metric happened to have a result.
    assert exit_errors(system_controller) == []


async def test_interrupted_run_in_which_every_request_failed_is_written(
    system_controller: SystemController,
) -> None:
    system_controller._profile_results = results(MEASURED, cancelled=True, failed=5)
    system_controller._interrupted_at = 100.0

    exporter_manager = await export(system_controller)

    exporter_manager.export_data.assert_awaited_once()
    assert len(exit_errors(system_controller)) == 1
    assert "All 5 inference request(s) failed" in exit_errors(system_controller)[0]


async def test_interrupted_run_with_measured_requests_has_no_exit_error(
    system_controller: SystemController,
) -> None:
    system_controller._profile_results = results(MEASURED, cancelled=True)
    system_controller._interrupted_at = 100.0

    exporter_manager = await export(system_controller)

    exporter_manager.export_data.assert_awaited_once()
    assert exit_errors(system_controller) == []


async def test_run_cancelled_for_a_failure_with_nothing_measured_says_no_results_came(
    system_controller: SystemController,
) -> None:
    system_controller._profile_results = results(cancelled=True)

    exporter_manager = await export(system_controller)

    exporter_manager.export_data.assert_not_awaited()
    assert "No profile results to export" in exit_errors(system_controller)[0]
