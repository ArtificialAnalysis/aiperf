# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the controller lets a run start on what it was told of the GPUs' power."""

import asyncio
from unittest.mock import MagicMock

import pytest

from aiperf.common.exceptions import LifecycleOperationError
from aiperf.common.messages import TelemetryStatusMessage
from aiperf.controller.system_controller import SystemController

NONE_READ = "no GPU gave a power reading"


def as_scenario_run(
    controller: SystemController, *, telemetry: bool = True, **cfg: object
) -> None:
    values = {"scenario": "agentperf-v2", "server_cannot_report": [], "unsafe_override": False} | cfg  # fmt: skip
    controller.run = MagicMock()
    controller.warning = MagicMock()
    controller.run.cfg.gpu_telemetry.enabled = telemetry
    controller.run.cfg.gpu_telemetry.serving_gpus = ["GPU-a"]
    for name, value in values.items():
        setattr(controller.run.cfg, name, value)


async def told(controller: SystemController, problem: str | None) -> None:
    await controller._on_telemetry_status_message(
        TelemetryStatusMessage(
            service_id="telemetry", enabled=True, power_problem=problem
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("telemetry", [True, False], ids=["none-read", "switched-off"])
async def test_power_gate_refuses_when_power_cannot_be_read(
    system_controller: SystemController, telemetry: bool
) -> None:
    await told(system_controller, NONE_READ)
    as_scenario_run(system_controller, telemetry=telemetry)

    with pytest.raises(LifecycleOperationError):
        await system_controller._verify_gpu_power_readable()


@pytest.mark.asyncio
async def test_power_gate_overridden_run_goes_on_and_is_told_why(
    system_controller: SystemController,
) -> None:
    await told(system_controller, NONE_READ)
    as_scenario_run(system_controller, unsafe_override=True)

    await system_controller._verify_gpu_power_readable()

    assert NONE_READ in system_controller.warning.call_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param({"scenario": None}, id="no-scenario"),
        pytest.param({"server_cannot_report": ["power"]}, id="declared"),
    ],
)
async def test_power_gate_run_that_need_not_give_it_is_not_asked(
    system_controller: SystemController, cfg: dict[str, object]
) -> None:
    await told(system_controller, NONE_READ)
    as_scenario_run(system_controller, **cfg)

    await system_controller._verify_gpu_power_readable()

    system_controller.warning.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [True, False])
async def test_power_gate_run_that_names_no_gpus_starts_with_a_warning(
    system_controller: SystemController, named: bool
) -> None:
    await told(system_controller, None)
    as_scenario_run(system_controller)
    if not named:
        system_controller.run.cfg.gpu_telemetry.serving_gpus = []

    await system_controller._verify_gpu_power_readable()

    assert system_controller.warning.called is not named


@pytest.mark.asyncio
async def test_power_gate_word_that_never_comes_does_not_refuse_the_run(
    system_controller: SystemController, monkeypatch: pytest.MonkeyPatch
) -> None:
    as_scenario_run(system_controller)

    async def out_of_time(waiting, _timeout) -> None:
        waiting.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", out_of_time)

    await system_controller._verify_gpu_power_readable()
