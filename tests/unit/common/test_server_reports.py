# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from aiperf.common.server_reports import (
    holds_engine_metrics,
    how_to_declare,
    why_metrics_cannot_be_used,
)

# Names the router of vLLM's production stack gives as its own.
VLLM_ROUTER_PAGE = """# TYPE vllm:current_qps gauge
vllm:current_qps{server="http://a:8000"} 1.0
vllm:healthy_pods_total{server="http://a:8000"} 1.0
vllm:num_requests_running{server="http://a:8000"} 3.0
"""


@pytest.mark.parametrize(
    ("page", "holds"),
    [
        pytest.param('vllm:cache_config_info{block_size="16"} 1.0\n', True, id="vllm"),
        pytest.param("sglang:num_running_reqs 1.0\n", True, id="sglang"),
        pytest.param("trtllm_request_success_total 1.0\n", True, id="tensorrt-llm"),
        pytest.param("# TYPE vllm:generation_tokens_total counter\n", True, id="vllm-that-has-served-nothing"),
        pytest.param(VLLM_ROUTER_PAGE, False, id="vllms-own-router"),
        pytest.param('dynamo_frontend_requests_total{model="m"} 3\n', False, id="dynamo"),
        pytest.param('[{"iter": 1, "numActiveRequests": 2}]', False, id="json"),
        pytest.param("", False, id="empty-page"),
    ],
)  # fmt: skip
def test_holds_engine_metrics(page: str, holds: bool) -> None:
    assert holds_engine_metrics(page) is holds


@pytest.mark.parametrize(
    ("found", "unanswered", "says"),
    [
        pytest.param(True, [], None, id="one-address-gives-the-engines"),
        # Two servers behind a router, and one of them does not answer.
        pytest.param(True, ["http://b/metrics"], "http://b/metrics gave no metrics", id="one-server-is-down"),
        pytest.param(False, ["http://a/metrics"], "http://a/metrics gave no metrics", id="nothing-answered"),
        pytest.param(False, [], "no address gave a metric of the engine itself", id="only-a-routers"),
    ],
)  # fmt: skip
def test_why_metrics_cannot_be_used(
    found: bool, unanswered: list[str], says: str | None
) -> None:
    why = why_metrics_cannot_be_used(engine_metrics_found=found, unanswered=unanswered)

    assert (why is None) is (says is None)
    assert says is None or says in why


def test_how_to_declare_keeps_what_was_declared() -> None:
    # The option given again replaces what it said before.
    assert "--server-cannot-report metrics finish_reasons," in how_to_declare("finish_reasons", ["metrics"])  # fmt: skip
    assert "--server-cannot-report metrics," in how_to_declare("metrics", [])
