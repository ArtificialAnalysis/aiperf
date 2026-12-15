# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    CounterSeries,
    CounterStats,
)
from aiperf.metrics.run_checks import check_acceptance_length


def test_check_acceptance_length_per_request_length_is_ok() -> None:
    check = check_acceptance_length(
        None, 2.5, endpoints_configured=[], endpoints_reachable=[]
    )

    assert (check.status, check.value) == (RunCheckStatus.OK, 2.5)


URL = "http://server:8000/metrics"


END_NS = 4_000 * NANOS_PER_SECOND


def collected(*names: str, stopped_s: float = 1) -> SimpleNamespace:
    """What the run gathered from one endpoint, last read ``stopped_s`` before the run's end."""
    info = SimpleNamespace(last_fetch_ns=END_NS - stopped_s * NANOS_PER_SECOND)
    return SimpleNamespace(end_ns=END_NS, endpoint_summaries={URL: SimpleNamespace(metrics=dict.fromkeys(names), info=info)})  # fmt: skip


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


def with_drafts(stopped_s: float) -> SimpleNamespace:
    """vLLM's counters of a run that accepted 1.5 tokens for each draft."""
    results = collected("vllm:generation_tokens", stopped_s=stopped_s)
    for name, total in (("accepted_tokens", 30.0), ("drafts", 20.0)):
        series = CounterSeries(labels={}, stats=CounterStats(total=total))
        metric = CounterMetricData(description="", series=[series])
        results.endpoint_summaries[URL].metrics[f"vllm:spec_decode_num_{name}"] = metric
    return results


@pytest.mark.parametrize(("stopped_s", "status"), [(10, RunCheckStatus.OK), (600, RunCheckStatus.NOT_REPORTED)])  # fmt: skip
def test_check_acceptance_length_from_metrics_that_stopped_is_given_and_flagged(
    stopped_s: float, status: RunCheckStatus
) -> None:
    check = check_acceptance_length(with_drafts(stopped_s), None, endpoints_configured=[URL], endpoints_reachable=[URL])  # fmt: skip

    assert (check.status, check.value) == (status, 2.5)
    assert ("stopped answering 600 s before the run ended" in check.detail) is (stopped_s == 600)  # fmt: skip


def test_check_acceptance_length_metrics_that_stopped_flag_a_server_that_gave_none() -> (
    None
):
    results = collected("vllm:generation_tokens", stopped_s=600)

    check = check_acceptance_length(results, None, endpoints_configured=[URL], endpoints_reachable=[URL])  # fmt: skip

    assert check.status == RunCheckStatus.NOT_REPORTED


def test_check_acceptance_length_carried_by_the_replies_needs_no_metrics() -> None:
    results = collected("vllm:generation_tokens", stopped_s=600)

    check = check_acceptance_length(results, 2.5, endpoints_configured=[URL], endpoints_reachable=[URL])  # fmt: skip

    assert check.status == RunCheckStatus.OK
