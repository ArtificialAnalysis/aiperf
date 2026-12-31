# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.scenario.base import LoopRules

RULES = LoopRules(
    burn_in_seconds=0,
    measure_wait_cap_seconds=1800,
    set_hours=(16, 32, 64),
    longest_pass_seconds=4500,
)
NO_SETTINGS = {
    "set_hours": None,
    "longest_pass_seconds": None,
    "measure_for_seconds": None,
    "measure_wait_cap_seconds": None,
    "first_token_wait_cap_seconds": None,
}


def test_for_run_dataset_rung_is_the_loop() -> None:
    rules = RULES.for_run(users=16, rung_hours=21.339, **NO_SETTINGS)

    assert rules.rung_hours == 21.339


def test_for_run_settings_that_match_the_rung_are_accepted() -> None:
    # Kimi K3.1 Pro at 16 users, as the earlier tutorial set them: one lane's share of 21.339 hours, plus a second.
    settings = NO_SETTINGS | {"set_hours": 21.339, "longest_pass_seconds": 4803}

    rules = RULES.for_run(users=16, rung_hours=21.339, **settings)

    assert rules.rung_hours == 21.339


@pytest.mark.parametrize(
    "setting, value, variable",
    [
        param("set_hours", 11.314, "AIPERF_LOOP_SET_HOURS", id="another-rung"),
        param("longest_pass_seconds", 9000, "AIPERF_LOOP_LONGEST_PASS_SECONDS", id="a-longer-pass"),
    ],
)  # fmt: skip
def test_for_run_setting_that_differs_from_the_rung_is_refused(
    setting: str, value: float, variable: str
) -> None:
    with pytest.raises(ValueError, match=variable):
        RULES.for_run(users=16, rung_hours=21.339, **NO_SETTINGS | {setting: value})


def test_for_run_dataset_without_rungs_takes_the_settings() -> None:
    settings = NO_SETTINGS | {"set_hours": 8.0, "longest_pass_seconds": 600}

    rules = RULES.for_run(users=4, rung_hours=None, **settings)

    assert rules.set_hours == (8.0,)
    assert rules.longest_pass_seconds == 600
    assert rules.rung_hours is None


def test_for_run_dataset_without_rungs_or_settings_keeps_the_scenario_rules() -> None:
    assert RULES.for_run(users=4, rung_hours=None, **NO_SETTINGS) == RULES


@pytest.mark.parametrize("rung_hours", [param(None, id="no-rung"), param(21.339, id="rung")])  # fmt: skip
def test_for_run_time_settings_apply_with_or_without_a_rung(
    rung_hours: float | None,
) -> None:
    times = {
        "measure_wait_cap_seconds": 7200,
        "measure_for_seconds": 600,
        "first_token_wait_cap_seconds": 60,
    }

    rules = RULES.for_run(users=16, rung_hours=rung_hours, **NO_SETTINGS | times)

    assert rules.model_dump(include=times.keys()) == times
