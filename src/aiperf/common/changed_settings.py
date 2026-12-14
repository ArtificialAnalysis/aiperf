# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which AIPERF_* environment settings a run changed from their defaults."""

from typing import Any

from pydantic import SecretBytes, SecretStr
from pydantic_core import to_jsonable_python
from pydantic_settings import BaseSettings

from aiperf.common.environment import Environment

MASKED = "<masked>"
_SECRET_ENDINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def changed_settings(environment: BaseSettings = Environment) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Every setting whose value is not its default, by the name of its environment variable.

    A run reads these from the environment and its command does not show them, so its results name them. A text
    value whose name ends in KEY, TOKEN, SECRET or PASSWORD is masked.
    """
    changed: dict[str, dict[str, Any]] = {}
    for group in type(environment).model_fields:
        settings = getattr(environment, group)
        if not isinstance(settings, BaseSettings):
            continue
        prefix = settings.model_config.get("env_prefix") or ""
        for name, field in type(settings).model_fields.items():
            value = getattr(settings, name)
            default = field.get_default(call_default_factory=True)
            if value != default:
                changed[prefix + name] = {
                    "value": _shown(name, value),
                    "default": _shown(name, default),
                }
    return dict(sorted(changed.items()))


def _shown(name: str, value: Any) -> Any:
    secret = isinstance(value, SecretStr | SecretBytes) or (
        isinstance(value, str) and name.endswith(_SECRET_ENDINGS)
    )
    if secret:
        return MASKED if value else ""
    return to_jsonable_python(value, fallback=str)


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
