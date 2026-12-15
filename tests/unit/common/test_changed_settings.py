# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from aiperf.common.changed_settings import (
    MASKED,
    changed_settings,
    changed_settings_line,
)
from aiperf.common.environment import _Environment


@pytest.fixture
def no_aiperf_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An environment with no AIPERF_* variable, away from any .env file."""
    import os

    for name in list(os.environ):
        if name.startswith("AIPERF_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def test_changed_settings_with_nothing_set_is_empty(no_aiperf_settings: None) -> None:
    assert changed_settings(_Environment()) == {}


def test_changed_settings_names_a_setting_with_its_value_and_default(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "7200")
    monkeypatch.setenv("AIPERF_HTTP_TCP_USER_TIMEOUT", "900000")

    assert changed_settings(_Environment()) == {
        "AIPERF_HTTP_TCP_USER_TIMEOUT": {"value": 900000, "default": 30000},
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS": {"value": 7200.0, "default": None},
    }


def test_changed_settings_gives_the_scenarios_margin_as_the_one_that_was_replaced(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "0")

    changed = changed_settings(_Environment(), SCENARIOS["agentperf-v2"])

    assert changed == {
        "AIPERF_LOOP_MEASURE_MARGIN_SECONDS": {"value": 0.0, "default": 600}
    }


def test_changed_settings_margin_set_to_the_scenarios_own_is_no_change(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv("AIPERF_LOOP_MEASURE_MARGIN_SECONDS", "600")

    assert changed_settings(_Environment(), SCENARIOS["agentperf-v2"]) == {}


def test_changed_settings_gives_the_scenarios_start_limit_as_the_one_that_was_replaced(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The setting has no default of its own. A run that tripled the scenario's limit must not read as one that
    # brought a limit in.
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "5400")

    changed = changed_settings(_Environment(), SCENARIOS["agentperf-v2"])

    assert changed == {
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS": {"value": 5400.0, "default": 1800}
    }
    assert changed_settings_line(changed) == (
        "Settings changed from their defaults by the environment: "
        "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS=5400.0 (default 1800.0)."
    )


def test_changed_settings_leaves_out_a_start_limit_set_to_the_scenarios_own(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "1800")

    assert changed_settings(_Environment(), SCENARIOS["agentperf-v2"]) == {}


def test_changed_settings_leaves_out_a_setting_set_to_its_default(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIPERF_HTTP_TCP_USER_TIMEOUT", "30000")

    assert changed_settings(_Environment()) == {}


class _Service(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AIPERF_TEST_SERVICE_")

    API_KEY: str = Field(default="")
    PASSPHRASE: SecretStr = Field(default=SecretStr(""))
    KEY_COUNT: int = Field(default=1)
    CACHE_DIR: Path | None = Field(default=None)
    HOSTS: list[str] = Field(default_factory=list)


class _Settings(BaseSettings):
    SERVICE: _Service = Field(default_factory=_Service)


def test_changed_settings_masks_a_secret_and_shows_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIPERF_TEST_SERVICE_API_KEY", "not-for-the-results")
    monkeypatch.setenv("AIPERF_TEST_SERVICE_PASSPHRASE", "nor-this")
    monkeypatch.setenv("AIPERF_TEST_SERVICE_KEY_COUNT", "3")
    monkeypatch.setenv("AIPERF_TEST_SERVICE_CACHE_DIR", "/tmp/cache")
    monkeypatch.setenv("AIPERF_TEST_SERVICE_HOSTS", '["a", "b"]')

    changed = changed_settings(_Settings())

    assert changed == {
        "AIPERF_TEST_SERVICE_API_KEY": {"value": MASKED, "default": ""},
        "AIPERF_TEST_SERVICE_CACHE_DIR": {"value": "/tmp/cache", "default": None},
        "AIPERF_TEST_SERVICE_HOSTS": {"value": ["a", "b"], "default": []},
        "AIPERF_TEST_SERVICE_KEY_COUNT": {"value": 3, "default": 1},
        "AIPERF_TEST_SERVICE_PASSPHRASE": {"value": MASKED, "default": ""},
    }
    assert "not-for-the-results" not in str(changed)
    assert "nor-this" not in str(changed)


class _SetByTheMachine(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AIPERF_TEST_MACHINE_")

    FAST_LOOP: bool = Field(default=True)
    ENDPOINTS: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_fast_loop_on_this_machine(self) -> "_SetByTheMachine":
        self.FAST_LOOP = False
        return self


class _MachineSettings(BaseSettings):
    MACHINE: _SetByTheMachine = Field(default_factory=_SetByTheMachine)


def test_changed_settings_leaves_out_a_setting_its_own_validator_set() -> None:
    assert changed_settings(_MachineSettings()) == {}


def test_changed_settings_masks_a_login_in_a_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "AIPERF_TEST_MACHINE_ENDPOINTS",
        '["http://reader:hunter2@gpu-1:9400/metrics", "http://gpu-2:9400/metrics"]',
    )

    changed = changed_settings(_MachineSettings())

    assert changed["AIPERF_TEST_MACHINE_ENDPOINTS"]["value"] == [
        f"http://{MASKED}@gpu-1:9400/metrics",
        "http://gpu-2:9400/metrics",
    ]


def test_changed_settings_line_names_each_setting_and_its_default() -> None:
    line = changed_settings_line(
        {
            "AIPERF_HTTP_TCP_USER_TIMEOUT": {"value": 900000, "default": 30000},
            "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS": {"value": 7200.0, "default": None},
        }
    )

    assert line == (
        "Settings changed from their defaults by the environment: AIPERF_HTTP_TCP_USER_TIMEOUT=900000 "
        "(default 30000); AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS=7200.0 (default not set)."
    )


def test_changed_settings_line_with_nothing_changed_is_none() -> None:
    assert changed_settings_line({}) is None
