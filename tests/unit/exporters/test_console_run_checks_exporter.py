# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.run_check_models import RunCheck, RunStop
from aiperf.exporters.console_run_checks_exporter import ConsoleRunChecksExporter

WINDOW = MeasuringWindow(start_ns=0, end_ns=10**9, ended_by="cancel")
STOP = RunStop(reason="dead_server", detail="the server is gone")
INTERRUPTED = "The run was interrupted, which makes it invalid."
NOT_MEASURED = "Measuring had not started, so there is no speed."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ended", "window", "says"),
    [
        pytest.param({"was_cancelled": True}, None, [INTERRUPTED, NOT_MEASURED], id="interrupted-before-measuring"),
        pytest.param({"was_cancelled": True}, WINDOW, [INTERRUPTED], id="interrupted-while-measuring"),
        pytest.param({"run_stop": STOP}, None, ["stopped early (dead_server)", NOT_MEASURED], id="stopped-before-measuring"),
        pytest.param({}, WINDOW, [], id="ran-to-its-end"),
    ],
)  # fmt: skip
async def test_export_says_why_a_run_ended_early_and_whether_it_had_measured(
    ended: dict[str, object], window: MeasuringWindow | None, says: list[str]
) -> None:
    check = RunCheck(name="completion", status=RunCheckStatus.OK, limits="", detail="")
    results = SimpleNamespace(run_checks=[check], loop_run=LoopRun(lanes=2, window=window), **ended)  # fmt: skip
    exporter = ConsoleRunChecksExporter(SimpleNamespace(results=results, cfg=SimpleNamespace(scenario="agentperf-v2")))  # fmt: skip
    output = StringIO()

    await exporter.export(Console(file=output, width=200))

    printed = output.getvalue()
    assert all(line in printed for line in says)
    assert (INTERRUPTED in printed) is (INTERRUPTED in says)
    assert (NOT_MEASURED in printed) is (NOT_MEASURED in says)
