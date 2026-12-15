# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.enums import RunCheckStatus
from aiperf.metrics.run_checks import check_acceptance_length


def test_check_acceptance_length_per_request_length_is_ok() -> None:
    check = check_acceptance_length(
        None, 2.5, endpoints_configured=[], endpoints_reachable=[]
    )

    assert (check.status, check.value) == (RunCheckStatus.OK, 2.5)


URL = "http://server:8000/metrics"


@pytest.mark.parametrize(
    ("configured", "reachable", "status"),
    [
        # A server with no speculative decoding has none to report.
        pytest.param([URL], [URL], RunCheckStatus.NOT_APPLICABLE, id="metrics-read-and-hold-none"),
        # Nothing then shows whether the server uses it.
        pytest.param([URL], [], RunCheckStatus.NOT_REPORTED, id="metrics-unreachable"),
        pytest.param([], [], RunCheckStatus.NOT_REPORTED, id="metrics-not-collected"),
    ],
)  # fmt: skip
def test_check_acceptance_length_none_is_a_flag_only_when_the_metrics_were_not_read(
    configured: list[str], reachable: list[str], status: RunCheckStatus
) -> None:
    check = check_acceptance_length(
        None, None, endpoints_configured=configured, endpoints_reachable=reachable
    )

    assert check.status == status
    assert "should report one" in check.detail


def test_check_acceptance_length_metrics_that_are_not_the_engines_are_a_flag() -> None:
    # As behind Dynamo: its own page was read, while the engine used speculative decoding unseen.
    check = check_acceptance_length(None, None, endpoints_configured=[URL], endpoints_reachable=[URL], engine_series_found=False)  # fmt: skip

    assert check.status == RunCheckStatus.NOT_REPORTED
    assert "none of the serving engine's own series" in check.detail
