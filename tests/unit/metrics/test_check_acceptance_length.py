# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from aiperf.common.enums import RunCheckStatus
from aiperf.metrics.run_checks import check_acceptance_length


def test_check_acceptance_length_per_request_length_is_ok() -> None:
    check = check_acceptance_length(
        None, 2.5, endpoints_configured=[], endpoints_reachable=[]
    )

    assert (check.status, check.value) == (RunCheckStatus.OK, 2.5)


URL = "http://server:8000/metrics"


def collected(*names: str) -> SimpleNamespace:
    """What the run gathered from one endpoint: only the names matter here."""
    return SimpleNamespace(endpoint_summaries={URL: SimpleNamespace(metrics=dict.fromkeys(names))})  # fmt: skip


@pytest.mark.parametrize(
    ("results", "configured", "reachable", "unanswered", "status"),
    [
        # A server with no speculative decoding has none to report.
        pytest.param(collected("vllm:generation_tokens"), [URL], [URL], [], RunCheckStatus.NOT_APPLICABLE, id="the-engines-own-and-none-there"),
        # In the rest nothing shows whether the server uses it.
        pytest.param(None, [URL], [], [], RunCheckStatus.NOT_REPORTED, id="unreachable"),
        pytest.param(None, [], [], [], RunCheckStatus.NOT_REPORTED, id="not-collected"),
        pytest.param(collected("dynamo_frontend_requests"), [URL], [URL], [], RunCheckStatus.NOT_REPORTED, id="a-front-ends"),
        pytest.param(collected("vllm:current_qps"), [URL], [URL], [], RunCheckStatus.NOT_REPORTED, id="vllms-routers"),
        pytest.param(None, [URL], [URL], [], RunCheckStatus.NOT_REPORTED, id="stopped-answering-after-the-start"),
        pytest.param(collected("vllm:generation_tokens"), [URL], [URL], ["http://b/metrics"], RunCheckStatus.NOT_REPORTED, id="one-of-two-servers"),
    ],
)  # fmt: skip
def test_check_acceptance_length_none_is_a_flag_unless_every_servers_own_metrics_were_read(
    results: SimpleNamespace | None, configured: list[str], reachable: list[str], unanswered: list[str], status: RunCheckStatus
) -> None:  # fmt: skip
    check = check_acceptance_length(results, None, endpoints_configured=configured, endpoints_reachable=reachable, unanswered=unanswered)  # fmt: skip

    assert check.status == status
    assert "should report one" in check.detail
    assert all(url in check.detail for url in unanswered)


def test_check_acceptance_length_declared_run_says_so() -> None:
    check = check_acceptance_length(None, None, endpoints_configured=[URL], endpoints_reachable=[], declared=True)  # fmt: skip

    assert check.status == RunCheckStatus.NOT_REPORTED
    assert "Declared with --server-cannot-report." in check.detail
