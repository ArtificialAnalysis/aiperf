# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.server_reports import (
    holds_engine_series,
    why_metrics_cannot_be_used,
)

DYNAMO_PAGE = """# HELP dynamo_frontend_requests_total Requests
# TYPE dynamo_frontend_requests_total counter
dynamo_frontend_requests_total{model="m"} 3
"""


@pytest.mark.parametrize(
    ("page", "holds"),
    [
        pytest.param('vllm:num_requests_running{engine="0"} 1.0\n', True, id="vllm"),
        pytest.param("sglang:num_running_reqs 1.0\n", True, id="sglang"),
        pytest.param("trtllm_request_success_total 1.0\n", True, id="tensorrt-llm"),
        pytest.param(DYNAMO_PAGE, False, id="front-end-of-its-own"),
        pytest.param("# HELP vllm:num_requests_running Requests\n", False, id="a-comment-is-no-series"),
        pytest.param("", False, id="empty-page"),
    ],
)  # fmt: skip
def test_holds_engine_series(page: str, holds: bool) -> None:
    assert holds_engine_series(page) is holds


@pytest.mark.parametrize(
    ("collected", "found", "unreachable", "says"),
    [
        pytest.param(True, True, [], None, id="one-address-gives-the-engines"),
        pytest.param(False, False, [], "switched off", id="collection-switched-off"),
        # Two servers behind a router, and one of them does not answer.
        pytest.param(True, True, ["http://b/metrics"], "http://b/metrics did not answer", id="one-given-address-is-down"),
        pytest.param(True, False, [], "no address gave a metric of the serving engine itself", id="only-a-routers"),
    ],
)  # fmt: skip
def test_why_metrics_cannot_be_used(
    collected: bool, found: bool, unreachable: list[str], says: str | None
) -> None:
    why = why_metrics_cannot_be_used(
        collected=collected, engine_series_found=found, given_unreachable=unreachable
    )

    assert (why is None) is (says is None)
    assert says is None or says in why
