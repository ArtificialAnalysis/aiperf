# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which AIPERF_* environment settings a run changed from their defaults."""

import re
from typing import Any

from pydantic import SecretBytes, SecretStr
from pydantic_core import to_jsonable_python
from pydantic_settings import BaseSettings

from aiperf.common.environment import Environment

MASKED = "<masked>"
_SECRET_ENDINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
_URL_LOGIN = re.compile(r"://[^/@\s]+@")


_REPLACES_THE_SCENARIOS = {
    "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS": "measure_wait_cap_seconds",
    "AIPERF_LOOP_FIRST_TOKEN_WAIT_CAP_SECONDS": "first_token_wait_cap_seconds",
}
"""Settings with no default of their own: each replaces this rule of the scenario's loop."""


def changed_settings(
    environment: BaseSettings = Environment, scenario: Any = None
) -> dict[str, dict[str, Any]]:
    """Every setting whose value is not its default, by the name of its environment variable.

    The limits on waiting have no default of their own: each replaces the scenario's, so the scenario's is given as
    its default. Without that a run that tripled the limit would read as one that brought a limit in. A setting the
    scenario sets has the scenario's value as its default, so a run that leaves it alone changed nothing.

    A run reads these from the environment and its command does not show them, so its results name them. The
    default is the value the setting has with nothing set, after its validators: one of them may set it by the
    machine. A text value whose name ends in KEY, TOKEN, SECRET or PASSWORD is masked, and so is a login in a URL.
    """
    changed: dict[str, dict[str, Any]] = {}
    for group in type(environment).model_fields:
        settings = getattr(environment, group)
        if not isinstance(settings, BaseSettings):
            continue
        prefix = settings.model_config.get("env_prefix") or ""
        unset = _with_nothing_set(type(settings))
        for name in type(settings).model_fields:
            value, default = getattr(settings, name), getattr(unset, name)
            if value != default:
                changed[prefix + name] = {
                    "value": _shown(name, value),
                    "default": _shown(name, default),
                }
    _against_scenario_defaults(changed, environment, scenario)
    loop = getattr(scenario, "loop", None)
    for name, rule in _REPLACES_THE_SCENARIOS.items():
        if name not in changed or loop is None:
            continue
        if changed[name]["value"] == getattr(loop, rule):
            del changed[name]
        else:
            changed[name]["default"] = getattr(loop, rule)
    return dict(sorted(changed.items()))


def _against_scenario_defaults(
    changed: dict[str, dict[str, Any]], environment: BaseSettings, scenario: Any
) -> None:
    """Give each setting the scenario sets the scenario's value as its default, in ``changed``."""
    for group, values in (
        getattr(scenario, "environment_defaults", None) or {}
    ).items():
        settings = getattr(environment, group)
        prefix = settings.model_config.get("env_prefix") or ""
        for name, scenario_default in values.items():
            value = getattr(settings, name)
            if value == scenario_default:
                changed.pop(prefix + name, None)
            else:
                changed[prefix + name] = {
                    "value": _shown(name, value),
                    "default": _shown(name, scenario_default),
                }


def _with_nothing_set(settings: type[BaseSettings]) -> BaseSettings:
    """The settings as they are with no environment variable and no .env file."""

    class _NothingSet(settings):
        @classmethod
        def settings_customise_sources(cls, settings_cls, init_settings, **others):  # noqa: ARG003
            return (init_settings,)

    return _NothingSet()


def _shown(name: str, value: Any) -> Any:
    secret = isinstance(value, SecretStr | SecretBytes) or (
        isinstance(value, str) and name.endswith(_SECRET_ENDINGS)
    )
    if secret:
        return MASKED if value else ""
    return _without_logins(to_jsonable_python(value, fallback=str))


def _without_logins(value: Any) -> Any:
    if isinstance(value, str):
        return _URL_LOGIN.sub(f"://{MASKED}@", value)
    if isinstance(value, list):
        return [_without_logins(item) for item in value]
    return value
