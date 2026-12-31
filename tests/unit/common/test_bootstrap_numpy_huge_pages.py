# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The records manager turns off NumPy's huge-page advice unless the user asked for it."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy
import pytest
from pytest import param

from aiperf.common import bootstrap
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.plugin.enums import ServiceType
from tests.harness import mock_plugin
from tests.unit.common.conftest import DummyService
from tests.unit.conftest import make_run_from_cli

ENV = "NUMPY_MADVISE_HUGEPAGE"


@pytest.fixture(autouse=True)
def unset_numpy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without the variable and remove it again afterwards."""
    # setenv first, so monkeypatch also undoes the code's os.environ.setdefault.
    monkeypatch.setenv(ENV, "0")
    monkeypatch.delenv(ENV)


def _numpy_with(
    set_advice: MagicMock | None, *, legacy: bool = False
) -> SimpleNamespace:
    multiarray = SimpleNamespace()
    if set_advice is not None:
        multiarray._set_madvise_hugepage = set_advice
    core = SimpleNamespace(multiarray=multiarray)
    return SimpleNamespace(core=core) if legacy else SimpleNamespace(_core=core)


@pytest.mark.parametrize(
    "env_value",
    [
        param(None, id="unset"),
        param("0", id="explicit_off"),
    ],
)  # fmt: skip
def test_disable_numpy_huge_page_advice_numpy_loaded_turns_advice_off(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None
) -> None:
    if env_value is not None:
        monkeypatch.setenv(ENV, env_value)
    set_advice = MagicMock()
    with patch.dict(sys.modules, {"numpy": _numpy_with(set_advice)}):
        bootstrap.disable_numpy_huge_page_advice()
    set_advice.assert_called_once_with(False)
    assert os.environ[ENV] == "0"


def test_disable_numpy_huge_page_advice_legacy_core_turns_advice_off() -> None:
    set_advice = MagicMock()
    with patch.dict(sys.modules, {"numpy": _numpy_with(set_advice, legacy=True)}):
        bootstrap.disable_numpy_huge_page_advice()
    set_advice.assert_called_once_with(False)


@pytest.mark.parametrize(
    "env_value",
    [
        param("1", id="on"),
        param("2", id="other_number"),
    ],
)  # fmt: skip
def test_disable_numpy_huge_page_advice_user_setting_is_kept(
    monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    monkeypatch.setenv(ENV, env_value)
    set_advice = MagicMock()
    with patch.dict(sys.modules, {"numpy": _numpy_with(set_advice)}):
        bootstrap.disable_numpy_huge_page_advice()
    set_advice.assert_not_called()
    assert os.environ[ENV] == env_value


def test_disable_numpy_huge_page_advice_numpy_not_loaded_only_sets_variable() -> None:
    with patch.dict(sys.modules):
        sys.modules.pop("numpy", None)
        bootstrap.disable_numpy_huge_page_advice()
        assert "numpy" not in sys.modules
    assert os.environ[ENV] == "0"


@pytest.mark.parametrize(
    "fake_numpy",
    [
        param(SimpleNamespace(), id="no_core"),
        param(SimpleNamespace(_core=SimpleNamespace()), id="no_multiarray"),
        param(_numpy_with(None), id="no_hook"),
    ],
)  # fmt: skip
def test_disable_numpy_huge_page_advice_missing_hook_warns(
    fake_numpy: SimpleNamespace,
) -> None:
    with (
        patch.dict(sys.modules, {"numpy": fake_numpy}),
        patch.object(bootstrap, "_logger") as logger,
    ):
        bootstrap.disable_numpy_huge_page_advice()
    logger.warning.assert_called_once()


@pytest.fixture
def real_numpy_advice() -> Iterator[SimpleNamespace]:
    """The installed NumPy's advice hooks, restored to their state afterwards."""
    core = getattr(numpy, "_core", None) or getattr(numpy, "core", None)
    multiarray = getattr(core, "multiarray", None)
    if not hasattr(multiarray, "_get_madvise_hugepage") or not hasattr(
        multiarray, "_set_madvise_hugepage"
    ):
        pytest.skip("this NumPy has no huge-page advice hooks")
    before = multiarray._get_madvise_hugepage()
    yield multiarray
    multiarray._set_madvise_hugepage(before)


def test_disable_numpy_huge_page_advice_real_numpy_turns_advice_off(
    real_numpy_advice: SimpleNamespace,
) -> None:
    real_numpy_advice._set_madvise_hugepage(True)
    bootstrap.disable_numpy_huge_page_advice()
    assert real_numpy_advice._get_madvise_hugepage() is False


class _RecordsManagerStandIn(DummyService):
    """A distinct class, so the plugin registry's class-to-name map of DummyService is untouched."""


class TestBootstrapServiceSelection:
    """Only the records manager, which builds the summary, changes the setting, and only on Linux."""

    @pytest.fixture(autouse=True)
    def setup_bootstrap_mocks(
        self,
        mock_psutil_process: MagicMock,
        mock_setup_child_process_logging: MagicMock,
        register_dummy_services: None,
    ) -> Iterator[None]:
        """Common bootstrap mocks, plus no real signal handler or log cleanup."""
        with (
            patch.object(bootstrap, "register_sigusr1_faulthandler"),
            patch.object(bootstrap, "sweep_stale_child_stderr_logs"),
            mock_plugin(
                "service",
                ServiceType.RECORDS_MANAGER,
                _RecordsManagerStandIn,
                metadata={"required": False, "auto_start": False, "disable_gc": False},
            ),
        ):
            yield

    @pytest.mark.parametrize(
        "service_type,is_linux,expected",
        [
            param(ServiceType.RECORDS_MANAGER, True, True, id="records_manager_linux"),
            param(ServiceType.RECORDS_MANAGER, False, False, id="records_manager_not_linux"),
            param("test_dummy", True, False, id="other_service_linux"),
        ],
    )  # fmt: skip
    def test_bootstrap_and_run_service_by_service_and_platform_changes_advice_as_expected(
        self,
        service_config_no_uvloop: CLIConfig,
        cli_config: CLIConfig,
        mock_log_queue: MagicMock,
        service_type: str,
        is_linux: bool,
        expected: bool,
    ) -> None:
        run = make_run_from_cli(cli_config)
        with (
            patch.object(bootstrap, "IS_LINUX", is_linux),
            patch.object(bootstrap, "disable_numpy_huge_page_advice") as disable,
        ):
            bootstrap.bootstrap_and_run_service(
                service_type,
                run=run,
                log_queue=mock_log_queue,
                service_id="test_service",
            )
        assert disable.called is expected
