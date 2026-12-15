# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import RunCheckStatus
from aiperf.metrics.run_checks import check_acceptance_length


def test_check_acceptance_length_per_request_length_is_ok() -> None:
    check = check_acceptance_length(
        None, 2.5, endpoints_configured=[], endpoints_reachable=[]
    )

    assert (check.status, check.value) == (RunCheckStatus.OK, 2.5)


def test_check_acceptance_length_none_anywhere_is_not_a_flag() -> None:
    # A server with no speculative decoding has none to report, and the client cannot tell which it is.
    check = check_acceptance_length(
        None, None, endpoints_configured=[], endpoints_reachable=[]
    )

    assert check.status == RunCheckStatus.NOT_APPLICABLE
    assert "should report one" in check.detail
