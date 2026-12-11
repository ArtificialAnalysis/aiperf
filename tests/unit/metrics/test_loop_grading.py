# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import orjson
import pytest
from pytest import approx, param

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import MeasuringWindow
from aiperf.common.models.pooled_speed_models import FirstTokenWaits
from aiperf.common.models.run_check_models import CheckLevels, RunCheck
from aiperf.common.scenario.model_settings import ModelSettings
from aiperf.metrics.loop_grading import (
    DEFAULT_LEVELS,
    all_traffic_checks,
    check_failed_requests,
    check_first_token_wait,
    check_looping_replies,
    check_output_in_capped_replies,
    check_output_vs_recorded,
    check_prompt_vs_recorded,
    check_replies_at_cap,
    check_throughput_collapse,
    check_time_after_last_content,
    levels_for,
    records_missing_check,
    request_checks,
    score_export,
)
from aiperf.metrics.loop_scoring import RequestRow

S = 1_000_000_000
OK, WARN, FAIL, UNAVAILABLE = (
    RunCheckStatus.OK,
    RunCheckStatus.WARN,
    RunCheckStatus.FAIL,
    RunCheckStatus.UNAVAILABLE,
)


def reply(
    tokens: float = 100.0,
    *,
    start_s: float = 0.0,
    end_s: float = 10.0,
    content_end_s: float | None = None,
    measured: bool = True,
    failed: bool = False,
    **fields: object,
) -> RequestRow:
    """A reply whose first token arrives as it is sent and whose content runs to its end."""
    return RequestRow(
        lane=0,
        measured=measured,
        start_ns=round(start_s * S),
        end_ns=round(end_s * S),
        first_token_ns=None if failed else round(start_s * S),
        output_tokens=0.0 if failed else tokens,
        failed=failed,
        replied=not failed,
        content_end_ns=round((end_s if content_end_s is None else content_end_s) * S),
        **fields,
    )


def status_and_value(check: RunCheck) -> tuple[RunCheckStatus, float | None]:
    return check.status, check.value


@pytest.mark.parametrize(
    ("served", "status"),
    [
        param(115.0, OK, id="fifteen-percent-over-is-ok"),
        param(116.0, WARN, id="over-fifteen-percent-flags"),
        param(84.0, WARN, id="over-fifteen-percent-under-flags"),
        param(80.0, WARN, id="twenty-percent-under-flags"),
        param(79.0, FAIL, id="over-twenty-percent-under-is-invalid"),
        param(130.0, WARN, id="thirty-percent-over-flags"),
        param(131.0, FAIL, id="over-thirty-percent-is-invalid"),
    ],
)  # fmt: skip
def test_check_output_vs_recorded_grades_total_output_against_the_recording(
    served: float, status: RunCheckStatus
) -> None:
    check = check_output_vs_recorded(
        [reply(served, recorded_output=100)], DEFAULT_LEVELS["output_vs_recorded"]
    )

    assert status_and_value(check) == (status, approx(served - 100))


def test_check_output_vs_recorded_recorded_reply_longer_than_the_cap_counts_as_the_cap() -> (
    None
):
    check = check_output_vs_recorded(
        [reply(200, recorded_output=500, max_tokens=200)],
        DEFAULT_LEVELS["output_vs_recorded"],
    )

    assert status_and_value(check) == (OK, approx(0))


def test_check_output_vs_recorded_no_recorded_lengths_is_unavailable() -> None:
    assert (
        check_output_vs_recorded(
            [reply(100)], DEFAULT_LEVELS["output_vs_recorded"]
        ).status
        == UNAVAILABLE
    )


def test_check_replies_at_cap_counts_replies_that_reached_max_tokens() -> None:
    replies = [reply(64, max_tokens=64, recorded_output=64) for _ in range(3)] + [
        reply(10, max_tokens=64) for _ in range(497)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (WARN, approx(0.6))
    assert "the recording reached it on 3 of those turns" in check.detail


def test_check_replies_at_cap_reply_the_server_says_it_cut_off_is_capped() -> None:
    # A server that applies a lower cap than the one sent reports finish_reason length.
    replies = [reply(10, max_tokens=64, finish_reason="length") for _ in range(3)] + [
        reply(10, max_tokens=64, finish_reason="stop") for _ in range(97)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (FAIL, approx(3.0))


def test_check_replies_at_cap_fewer_capped_replies_than_the_minimum_is_not_graded() -> (
    None
):
    replies = [reply(64, max_tokens=64) for _ in range(2)] + [reply(10, max_tokens=64)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    # Two of three replies is far over the level, but two capped replies are too few to judge.
    assert status_and_value(check) == (OK, approx(200 / 3))
    assert "Not graded: fewer than 3 capped replies" in check.detail


def test_check_replies_at_cap_run_with_no_capped_reply_is_not_called_ungraded() -> None:
    check = check_replies_at_cap([reply(10, max_tokens=64)], DEFAULT_LEVELS["replies_at_cap"])  # fmt: skip

    assert status_and_value(check) == (OK, approx(0))
    assert "Not graded" not in check.detail


def test_check_replies_at_cap_grades_against_the_models_own_levels() -> None:
    replies = [reply(64, max_tokens=64) for _ in range(3)] + [
        reply(10, max_tokens=64) for _ in range(2997)
    ]
    kimi = CheckLevels(flag_above=0.05, invalid_above=0.25, min_count=3)

    # 0.1% of replies: under the levels the client ships with, over Kimi's flag level.
    assert check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"]).status == OK
    assert check_replies_at_cap(replies, kimi).status == WARN


def test_check_output_in_capped_replies_grades_the_share_of_tokens() -> None:
    replies = [reply(20, max_tokens=20) for _ in range(3)] + [reply(940, max_tokens=4096)]  # fmt: skip

    check = check_output_in_capped_replies(
        replies, DEFAULT_LEVELS["output_in_capped_replies"]
    )

    assert status_and_value(check) == (WARN, approx(6.0))


def test_check_output_in_capped_replies_fewer_capped_replies_than_the_minimum_is_not_graded() -> (
    None
):
    replies = [reply(600, max_tokens=600), reply(400, max_tokens=4096)]

    check = check_output_in_capped_replies(
        replies, DEFAULT_LEVELS["output_in_capped_replies"]
    )

    assert status_and_value(check) == (OK, approx(60.0))


@pytest.mark.parametrize(
    ("tokens", "compression_pct", "loops"),
    [
        param(64, 85.0, 1, id="capped-and-repetitive-is-a-loop"),
        param(64, 80.0, 0, id="capped-at-the-line-is-not"),
        param(10, 85.0, 0, id="repetitive-but-not-capped-is-not"),
        param(64, None, 0, id="capped-with-no-text-is-not"),
    ],
)  # fmt: skip
def test_check_looping_replies_counts_capped_replies_that_repeat_themselves(
    tokens: float, compression_pct: float | None, loops: int
) -> None:
    replies = [reply(tokens, max_tokens=64, compression_pct=compression_pct)]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    # One reply of one: any loop is over the 0.5% that invalidates.
    assert status_and_value(check) == (FAIL if loops else OK, approx(100.0 * loops))


def test_check_looping_replies_one_loop_in_many_replies_flags() -> None:
    replies = [reply(64, max_tokens=64, compression_pct=90.0)] + [
        reply(10, max_tokens=64) for _ in range(399)
    ]

    assert (
        check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"]).status == WARN
    )


@pytest.mark.parametrize(
    ("content_end_s", "status"),
    [
        param(9.8, OK, id="two-percent-is-ok"),
        param(9.7, WARN, id="over-two-percent-flags"),
        param(8.9, FAIL, id="over-ten-percent-is-invalid"),
    ],
)  # fmt: skip
def test_check_time_after_last_content_grades_the_share_of_request_time(
    content_end_s: float, status: RunCheckStatus
) -> None:
    check = check_time_after_last_content([reply(end_s=10, content_end_s=content_end_s)], DEFAULT_LEVELS["time_after_last_content"])  # fmt: skip

    assert status_and_value(check) == (status, approx(10 * (10 - content_end_s)))


def test_check_prompt_vs_recorded_grades_served_prompt_tokens_against_the_recording() -> (
    None
):
    replies = [
        reply(prompt_tokens=1015, recorded_input=1000),
        # Left out: the server reported no prompt count, or the turn has no recorded one.
        reply(prompt_tokens=None, recorded_input=1000),
        reply(prompt_tokens=5000, recorded_input=None),
    ]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert status_and_value(check) == (WARN, approx(1.5))


def test_check_failed_requests_counts_failures_and_names_the_overflows() -> None:
    requests = [reply() for _ in range(98)] + [
        reply(failed=True),
        reply(failed=True, context_overflow=True, measured=False),
    ]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (FAIL, approx(2.0))
    assert "2 of 100 requests failed, 1 on context overflow" in check.detail


def test_check_throughput_collapse_counts_bins_under_half_the_median() -> None:
    # Four 5-minute bins; the third carries a tenth of the others' tokens.
    replies = [
        reply(tokens, start_s=300 * i, end_s=300 * (i + 1))
        for i, tokens in enumerate([3000, 3000, 300, 3000])
    ]
    window = MeasuringWindow(start_ns=0, end_ns=1200 * S, ended_by="time")

    check = check_throughput_collapse(
        replies, replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )

    assert status_and_value(check) == (WARN, 1)


def test_check_throughput_collapse_run_that_ended_by_slices_bins_between_measured_starts() -> (
    None
):
    replies = [reply(start_s=0, end_s=10), reply(start_s=650, end_s=660)]
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="slices")

    check = check_throughput_collapse(
        replies, replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )

    # Two bins between the first measured start and the last, not the twelve of the window.
    assert "of 2 bins" in check.detail


def test_check_throughput_collapse_under_two_bins_is_unavailable() -> None:
    replies = [reply(start_s=0, end_s=10), reply(start_s=500, end_s=510)]

    assert (
        check_throughput_collapse(
            replies, replies, None, DEFAULT_LEVELS["throughput_collapse"]
        ).status
        == UNAVAILABLE
    )


@pytest.mark.parametrize(
    ("longest_after_first_s", "status"),
    [
        param(300.0, OK, id="five-minutes-is-ok"),
        param(300.5, WARN, id="over-five-minutes-flags"),
        param(600.0, WARN, id="ten-minutes-flags"),
        param(600.5, FAIL, id="over-ten-minutes-is-invalid"),
        param(None, UNAVAILABLE, id="no-second-request"),
    ],
)  # fmt: skip
def test_check_first_token_wait_grades_the_longest_wait_after_each_lanes_first(
    longest_after_first_s: float | None, status: RunCheckStatus
) -> None:
    waits = FirstTokenWaits(longest_after_first_s=longest_after_first_s)

    assert (
        check_first_token_wait(waits, DEFAULT_LEVELS["first_token_wait"]).status
        == status
    )


def test_check_first_token_wait_export_that_names_no_lane_is_unavailable() -> None:
    assert (
        check_first_token_wait(None, DEFAULT_LEVELS["first_token_wait"]).status
        == UNAVAILABLE
    )


def test_request_checks_requests_sent_for_load_count_only_as_requests() -> None:
    rows = [
        reply(100, recorded_output=100),
        reply(900, recorded_output=100, measured=False),
        reply(failed=True, measured=False),
    ]

    checks = {
        check.name: check
        for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)
    }

    assert checks["output_vs_recorded"].value == approx(0)
    assert checks["failed_requests"].value == approx(100 / 3)


def test_request_checks_request_cut_off_by_the_runs_stop_counts_nowhere() -> None:
    rows = [reply(100, recorded_output=100), reply(failed=True, cancelled=True)]

    checks = {
        check.name: check
        for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)
    }

    assert checks["failed_requests"].value == approx(0)


def test_all_traffic_checks_count_replies_sent_past_slices_while_measuring() -> None:
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [
        reply(100, start_s=200, end_s=210, recorded_output=100),
        # Sent past its lane's slice: no part of the verdict, and three times the recorded length.
        reply(300, start_s=300, end_s=310, recorded_output=100, measured=False),
    ]

    verdict = {check.name: check for check in request_checks(rows, window, DEFAULT_LEVELS, waits=None)}  # fmt: skip
    all_traffic = {check.name: check for check in all_traffic_checks(rows, window, DEFAULT_LEVELS)}  # fmt: skip

    assert status_and_value(verdict["output_vs_recorded"]) == (OK, approx(0))
    assert status_and_value(all_traffic["output_vs_recorded"]) == (FAIL, approx(100))


def test_all_traffic_checks_leave_out_requests_not_in_flight_inside_the_window() -> (
    None
):
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [
        # Ended before measuring started, and sent after it ended.
        reply(900, start_s=0, end_s=90, recorded_output=100, measured=False),
        reply(900, start_s=1001, end_s=1100, recorded_output=100, measured=False),
        reply(100, start_s=200, end_s=210, recorded_output=100),
    ]

    all_traffic = {check.name: check for check in all_traffic_checks(rows, window, DEFAULT_LEVELS)}  # fmt: skip

    assert all_traffic["output_vs_recorded"].value == approx(0)


def test_all_traffic_checks_count_a_reply_in_flight_when_measuring_starts() -> None:
    # Pooled speed counts its waiting inside the window, so the checks look at it too.
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [reply(300, start_s=50, end_s=150, recorded_output=100, measured=False)]

    all_traffic = {check.name: check for check in all_traffic_checks(rows, window, DEFAULT_LEVELS)}  # fmt: skip

    assert status_and_value(all_traffic["output_vs_recorded"]) == (FAIL, approx(200))


def test_all_traffic_checks_looping_reply_sent_past_a_slice_is_counted() -> None:
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [reply(64, max_tokens=64, compression_pct=95.0, measured=False)] + [
        reply(10, max_tokens=64) for _ in range(9)
    ]

    verdict = {check.name: check for check in request_checks(rows, window, DEFAULT_LEVELS, waits=None)}  # fmt: skip
    all_traffic = {check.name: check for check in all_traffic_checks(rows, window, DEFAULT_LEVELS)}  # fmt: skip

    assert verdict["looping_replies"].value == approx(0)
    assert status_and_value(all_traffic["looping_replies"]) == (FAIL, approx(10))


def test_all_traffic_checks_run_that_never_measured_has_none() -> None:
    assert all_traffic_checks([reply()], None, DEFAULT_LEVELS) == []


def test_records_missing_check_fails_the_run() -> None:
    check = records_missing_check("The per-request file is missing.")

    assert (check.name, check.status) == ("request_records", FAIL)


def test_score_export_reads_the_requests_file(tmp_path: Path) -> None:
    line = {
        "metadata": {
            "benchmark_phase": "profiling",
            "lane": 0,
            "outside_slice": False,
            "request_start_ns": 10 * S,
            "request_end_ns": 12 * S,
            "recorded_tokens": {"input": 60, "output": 80},
        },
        "metrics": {
            "time_to_first_token": {"value": 500.0, "unit": "ms"},
            "output_sequence_length": {"value": 100, "unit": "tokens"},
        },
    }
    warmup = {**line, "metadata": {**line["metadata"], "benchmark_phase": "warmup"}}
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes(orjson.dumps(line) + b"\n" + orjson.dumps(warmup) + b"\n")

    score = score_export(requests_file, window=None)

    # One profiling reply: 100 tokens in 2 s, against 80 recorded.
    assert score.pooled_speed.slice_requests.tokens_per_second == approx(50.0)
    checks = {check.name: check for check in score.checks}
    assert checks["output_vs_recorded"].value == approx(25.0)
    assert list(checks) == [
        "output_vs_recorded",
        "replies_at_cap",
        "output_in_capped_replies",
        "looping_replies",
        "throughput_collapse",
        "time_after_last_content",
        "prompt_vs_recorded",
        "failed_requests",
        "first_token_wait",
    ]


@pytest.mark.parametrize(
    ("served", "status"),
    [
        param(1010, OK, id="one-percent-over-is-ok"),
        param(989, WARN, id="over-one-percent-under-flags"),
        param(1031, FAIL, id="over-three-percent-over-is-invalid"),
        param(969, FAIL, id="over-three-percent-under-is-invalid"),
    ],
)  # fmt: skip
def test_check_prompt_vs_recorded_levels(served: int, status: RunCheckStatus) -> None:
    replies = [reply(prompt_tokens=served, recorded_input=1000)]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert check.status == status


def test_levels_for_models_stated_levels_replace_the_shipped_ones() -> None:
    stated = CheckLevels(flag_above=0.05, invalid_above=0.25, min_count=3)
    settings = ModelSettings(model="kimi", sampling={}, checks={"replies_at_cap": stated})  # fmt: skip

    levels = levels_for(settings)

    assert levels["replies_at_cap"] == stated
    assert levels["failed_requests"] == DEFAULT_LEVELS["failed_requests"]


def test_levels_for_model_with_no_settings_gets_the_shipped_levels() -> None:
    assert levels_for(None) == DEFAULT_LEVELS


def test_levels_for_check_that_does_not_exist_is_refused() -> None:
    settings = ModelSettings(model="kimi", sampling={}, checks={"reply_at_cap": CheckLevels()})  # fmt: skip

    with pytest.raises(ValueError, match="reply_at_cap"):
        levels_for(settings)
