# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the controller lets a run start on what it was told of the server's metrics."""

import asyncio
from unittest.mock import MagicMock

import pytest

from aiperf.common.exceptions import LifecycleOperationError
from aiperf.common.messages import ServerMetricsStatusMessage
from aiperf.controller.system_controller import SystemController


def as_scenario_run(controller: SystemController, **cfg: object) -> None:
    values = {"scenario": "agentperf-v2", "server_cannot_report": [], "unsafe_override": False} | cfg  # fmt: skip
    controller.run = MagicMock()
    controller.run.cfg.server_metrics.enabled = True
    for name, value in values.items():
        setattr(controller.run.cfg, name, value)


async def told(controller: SystemController, **status: object) -> None:
    message = ServerMetricsStatusMessage(service_id="metrics", enabled=True, **status)
    controller._server_metrics_status = message
    controller._server_metrics_status_arrived.set()


@pytest.mark.asyncio
async def test_gate_refuses_when_no_engine_metrics_were_found(
    system_controller: SystemController,
) -> None:
    as_scenario_run(system_controller)
    await told(system_controller, engine_metrics_found=False)

    with pytest.raises(LifecycleOperationError):
        await system_controller._verify_engine_metrics_readable()


@pytest.mark.asyncio
async def test_gate_word_that_never_comes_does_not_refuse_the_run(
    system_controller: SystemController, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_scenario_run(system_controller)

    async def out_of_time(waiting, _timeout) -> None:
        waiting.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", out_of_time)

    await system_controller._verify_engine_metrics_readable()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param({"scenario": None}, id="no-scenario"),
        pytest.param({"server_cannot_report": ["metrics"]}, id="declared"),
    ],
)
async def test_gate_run_that_need_not_give_them_is_not_asked(
    system_controller: SystemController, cfg: dict[str, object]
) -> None:
    as_scenario_run(system_controller, **cfg)
    await told(system_controller, engine_metrics_found=False)

    await system_controller._verify_engine_metrics_readable()
