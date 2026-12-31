# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from aiperf.common.changed_settings import MASKED, changed_settings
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


@pytest.mark.parametrize(
    "name, scenarios_own",
    [
        ("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", 1800),
        ("AIPERF_LOOP_FIRST_TOKEN_WAIT_CAP_SECONDS", 900),
    ],
)
def test_changed_settings_gives_the_scenarios_limit_as_the_one_that_was_replaced(
    no_aiperf_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    scenarios_own: int,
) -> None:
    # The setting has no default of its own. A run that tripled the scenario's limit must not read as one that
    # brought a limit in.
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv(name, "5400")
    scenario = SCENARIOS["agentperf-v2"]
    environment = _Environment()

    with environment.defaults(scenario.environment_defaults):
        changed = changed_settings(environment, scenario)

    assert changed == {name: {"value": 5400.0, "default": scenarios_own}}


def test_changed_settings_leaves_out_a_start_limit_set_to_the_scenarios_own(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    monkeypatch.setenv("AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS", "1800")
    scenario = SCENARIOS["agentperf-v2"]
    environment = _Environment()

    with environment.defaults(scenario.environment_defaults):
        assert changed_settings(environment, scenario) == {}


def test_changed_settings_leaves_out_a_setting_the_scenario_sets(
    no_aiperf_settings: None,
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    scenario = SCENARIOS["agentperf-v2"]
    environment = _Environment()

    with environment.defaults(scenario.environment_defaults):
        assert changed_settings(environment, scenario) == {}


def test_changed_settings_gives_the_scenarios_value_as_the_default_of_a_setting_it_sets(
    no_aiperf_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiperf.common.scenario.registry import SCENARIOS

    scenario = SCENARIOS["agentperf-v2"]
    monkeypatch.setenv("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "600")
    environment = _Environment()

    with environment.defaults(scenario.environment_defaults):
        assert changed_settings(environment, scenario) == {
            "AIPERF_RECORD_PROGRESS_STALL_TIMEOUT": {"value": 600.0, "default": 0}
        }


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
