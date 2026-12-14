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


_START_LIMIT = "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS"


def changed_settings(
    environment: BaseSettings = Environment, scenario: Any = None
) -> dict[str, dict[str, Any]]:
    """Every setting whose value is not its default, by the name of its environment variable.

    The limit on the start has no default of its own: it replaces the scenario's, so the scenario's is given as
    its default. Without that a run that tripled the limit would read as one that brought a limit in.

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
    loop = getattr(scenario, "loop", None)
    if _START_LIMIT in changed and loop is not None:
        if changed[_START_LIMIT]["value"] == loop.measure_wait_cap_seconds:
            del changed[_START_LIMIT]
        else:
            changed[_START_LIMIT]["default"] = loop.measure_wait_cap_seconds
    return dict(sorted(changed.items()))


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


def changed_settings_line(changed: dict[str, dict[str, Any]]) -> str | None:
    """One line naming the changed settings for the end of a run; None when there are none."""
    if not changed:
        return None
    named = "; ".join(
        f"{name}={setting['value']} (default {_default_words(setting['default'])})"
        for name, setting in changed.items()
    )
    return f"Settings changed from their defaults by the environment: {named}."


def _default_words(default: Any) -> str:
    return "not set" if default is None else str(default)
