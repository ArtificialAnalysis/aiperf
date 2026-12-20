# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the controller writes the results of a run in which no request was measured."""

import pytest
from pytest import param

from aiperf.common.models import ProcessRecordsResult
from aiperf.common.models.record_models import MetricResult, ProfileResults
from aiperf.common.models.run_check_models import RunStop
from aiperf.controller.system_controller import SystemController

MEASURED = [MetricResult(tag="request_latency", header="Request Latency", unit="ms")]


def results(
    records: list[MetricResult] | None = None,
    *,
    stopped_by: str | None = None,
) -> ProcessRecordsResult:
    """What the records manager hands the controller at the end of a run."""
    return ProcessRecordsResult(
        results=ProfileResults(
            records=records or [],
            completed=0,
            start_ns=0,
            end_ns=1_000_000,
            run_stop=RunStop(reason=stopped_by, detail="Why.") if stopped_by else None,
        )
    )


@pytest.mark.parametrize(
    ("run", "written"),
    [
        param(results(MEASURED), True, id="requests-were-measured"),
        param(results(stopped_by="first_reply_cap"), True, id="stopped-before-any-request-was-measured"),
        param(results(), False, id="ended-with-nothing-measured-and-no-stop"),
    ],
)  # fmt: skip
def test_has_exportable_results(
    system_controller: SystemController,
    run: ProcessRecordsResult,
    written: bool,
) -> None:
    system_controller._profile_results = run

    assert system_controller._has_exportable_results() is written
