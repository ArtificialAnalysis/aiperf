# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long the GPUs are read before a run that counts power sends anything."""

from aiperf.common.constants import NANOS_PER_SECOND

IDLE_READ_SECONDS = 60
"""Idle power is the mean over this long before the run's first request."""
IDLE_READ_LIMIT_SECONDS = 180
"""The longest a run waits for enough readings, from an exporter that renews its page less often than most."""


def enough_idle_readings(first_ns: int, last_ns: int, until_ns: int) -> bool:
    """Whether a GPU's readings from ``first_ns`` to ``last_ns`` show what it drew in the idle minute before
    ``until_ns``.

    They have to cover half of that minute and be taken over 15 seconds or more. A single old one, kept from a reader
    that then failed, does not show it. A node read at two addresses gives that one twice.
    """
    idle_ns = IDLE_READ_SECONDS * NANOS_PER_SECOND
    return first_ns <= until_ns - idle_ns // 2 and last_ns - first_ns >= idle_ns // 4
