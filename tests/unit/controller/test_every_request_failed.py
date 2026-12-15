# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.models import ProfileResults
from aiperf.common.models.run_check_models import RunStop
from aiperf.controller.system_controller import every_request_failed_unreported


def results(succeeded: int, failed: int, stopped_by: str | None) -> ProfileResults:
    return ProfileResults(
        records=[],
        completed=succeeded + failed,
        start_ns=0,
        end_ns=1_000_000,
        successful_request_count=succeeded,
        error_request_count=failed,
        run_stop=RunStop(reason=stopped_by, detail="Why.") if stopped_by else None,
    )


@pytest.mark.parametrize(
    ("run", "needs_its_own_exit_error"),
    [
        param(results(0, 10, None), True, id="every-request-failed"),
        # A wrong URL and a short --benchmark-duration: the limit's stop carries no exit error of its own.
        param(results(0, 10, "run_limit"), True, id="every-request-failed-before-the-runs-own-limit"),
        # These stops already make the run exit with an error.
        param(results(0, 10, "dead_server"), False, id="every-request-failed-and-the-run-was-stopped-as-dead"),
        param(results(0, 0, "first_reply_cap"), False, id="no-reply-by-the-cap"),
        param(results(5, 5, "run_limit"), False, id="some-succeeded-before-the-limit"),
        param(results(10, 0, None), False, id="none-failed"),
    ],
)  # fmt: skip
def test_every_request_failed_unreported(
    run: ProfileResults, needs_its_own_exit_error: bool
) -> None:
    assert every_request_failed_unreported(run) is needs_its_own_exit_error
