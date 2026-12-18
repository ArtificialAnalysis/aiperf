# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.models.run_check_models import RunStop


def stop(reason: str | None) -> RunStop | None:
    return RunStop(reason=reason, detail="Why.") if reason else None


@pytest.mark.parametrize(
    ("earlier", "later", "kept"),
    [
        param(None, None, None, id="no-phase-stopped"),
        param(None, "dead_server", "dead_server", id="a-later-phase-stopped"),
        param("dead_server", None, "dead_server", id="a-later-phase-that-ran-to-its-end-wipes-nothing"),
        param("first_reply_cap", "dead_server", "first_reply_cap", id="the-earliest-stop-is-kept"),
        # The limit's stop makes no exit error, so it must not hide a stop that does.
        param("run_limit", "dead_server", "dead_server", id="a-limit-gives-way-to-any-other-stop"),
        param("dead_server", "run_limit", "dead_server", id="and-does-not-replace-one"),
    ],
)  # fmt: skip
def test_kept(earlier: str | None, later: str | None, kept: str | None) -> None:
    result = RunStop.kept(stop(earlier), stop(later))

    assert (result.reason if result else None) == kept
