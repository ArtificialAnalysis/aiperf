# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from pathlib import Path

import orjson
import pytest
from pytest import approx, param

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.pooled_speed_models import FirstTokenWaits
from aiperf.common.models.run_check_models import CheckLevels, RunCheck
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.model_settings import ModelSettings, load_model_settings
from aiperf.metrics.loop_grading import (
    CHECKS_THAT_READ,
    DEFAULT_LEVELS,
    check_burst_delivery,
    check_cache_misses,
    check_completion_in_slices,
    check_completion_in_window,
    check_failed_requests,
    check_first_token_wait,
    check_looping_replies,
    check_output_in_capped_replies,
    check_output_vs_recorded,
    check_prompt_vs_recorded,
    check_reasoning_share,
    check_replies_at_cap,
    check_rows_sound,
    check_throughput_collapse,
    check_time_after_last_content,
    check_tool_call_share,
    levels_for,
    records_missing_check,
    reply_checks,
    request_checks,
    score_export,
    slice_checks,
    without_requiring,
)
from aiperf.metrics.loop_scoring import (
    OutputArrivals,
    RequestRow,
    first_token_waits,
)

S = 1_000_000_000
NEUTRAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
OK, WARN, FAIL = RunCheckStatus.OK, RunCheckStatus.WARN, RunCheckStatus.FAIL
NOT_REPORTED = RunCheckStatus.NOT_REPORTED
NOT_APPLICABLE = RunCheckStatus.NOT_APPLICABLE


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
    """A reply whose first token arrives as it is sent and whose content runs to its end, and which the server
    ended of its own accord."""
    fields.setdefault("finish_reason", "stop")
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


def test_check_output_vs_recorded_no_recorded_lengths_is_not_applicable() -> None:
    assert (
        check_output_vs_recorded(
            [reply(100)], DEFAULT_LEVELS["output_vs_recorded"]
        ).status
        == NOT_APPLICABLE
    )


def test_check_replies_at_cap_counts_replies_that_reached_max_tokens() -> None:
    replies = [reply(64, max_tokens=64, recorded_output=64) for _ in range(3)] + [
        reply(10, max_tokens=64) for _ in range(497)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (WARN, approx(0.6))
    assert "the recording reached it on 3 of those turns" in check.detail
    assert "the server cut them" not in check.detail


def test_check_replies_at_cap_reply_the_server_says_it_cut_off_is_capped() -> None:
    # A server that applies a lower cap than the one sent reports finish_reason length.
    replies = [reply(10, max_tokens=64, finish_reason="length") for _ in range(3)] + [
        reply(10, max_tokens=64, finish_reason="stop") for _ in range(97)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (FAIL, approx(3.0))
    assert (
        "3 stopped below the cap their request asked for, 3 of them at exactly 10 tokens: the server cut them, "
        "with an output limit of its own." in check.detail
    )


def test_check_replies_at_cap_replies_cut_at_different_lengths_name_no_one_length() -> (
    None
):
    # The end of the server's context cuts each reply where its own prompt leaves off.
    cut = [reply(tokens, max_tokens=64, finish_reason="length") for tokens in (10, 20, 30)]  # fmt: skip
    replies = cut + [reply(10, max_tokens=64) for _ in range(97)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert "3 stopped below the cap their request asked for: the server cut them" in check.detail  # fmt: skip


def test_check_replies_at_cap_replies_cut_at_the_end_of_the_context_name_the_total() -> (
    None
):
    # As on a real run: each cut reply is of another length, and prompt and reply come to 262,144 every time.
    cut = [
        reply(tokens, max_tokens=32768, finish_reason="length", prompt_tokens=262144 - tokens)
        for tokens in (999, 1812, 953)
    ]  # fmt: skip
    replies = cut + [reply(10, max_tokens=32768, prompt_tokens=1000) for _ in range(97)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert (
        "3 stopped below the cap their request asked for, 3 of them where prompt and reply together came to "
        "exactly 262,144 tokens: the server cut them at the end of its context."
        in check.detail
    )


def test_check_replies_at_cap_two_replies_of_one_length_do_not_hide_a_context_limit() -> (
    None
):
    # Five replies end where prompt and reply reach 262,144; two of them happen to be of one length.
    cut = [
        reply(tokens, max_tokens=32768, finish_reason="length", prompt_tokens=262144 - tokens)
        for tokens in (1144, 1144, 953, 999, 1812)
    ]  # fmt: skip
    replies = cut + [reply(10, max_tokens=32768, prompt_tokens=1000) for _ in range(95)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert (
        "5 of them where prompt and reply together came to exactly 262,144 tokens"
        in check.detail
    )
    assert "output limit of its own" not in check.detail


def test_check_replies_at_cap_replies_alike_in_length_and_total_are_not_told_apart() -> (
    None
):
    # Three replies with the same prompt and the same length: an output limit and a context limit look the same.
    cut = [reply(2144, max_tokens=32768, finish_reason="length", prompt_tokens=260000) for _ in range(3)]  # fmt: skip
    replies = cut + [reply(10, max_tokens=32768, prompt_tokens=1000) for _ in range(97)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert (
        "with an output limit of its own or at the end of its context" in check.detail
    )


def test_check_replies_at_cap_reply_cut_with_no_cap_sent_is_not_called_below_its_cap() -> (
    None
):
    replies = [reply(10, finish_reason="length") for _ in range(3)] + [
        reply(10) for _ in range(97)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert "the server cut them" not in check.detail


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


def test_check_replies_at_cap_run_with_no_finish_reason_is_not_reported() -> None:
    # A cap the server applies below the one sent shows only in the finish reason.
    replies = [reply(10, max_tokens=64, finish_reason=None) for _ in range(5)]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (NOT_REPORTED, approx(0))
    assert "5 of 5 replies carried no finish reason" in check.detail


def test_check_replies_at_cap_finish_reason_on_only_some_replies_is_not_reported() -> (
    None
):
    # One reply that reports a finish reason must not vouch for the 999 that do not.
    replies = [reply(10, max_tokens=64)] + [
        reply(10, max_tokens=64, finish_reason=None) for _ in range(999)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (NOT_REPORTED, approx(0))
    assert "999 of 1,000 replies carried no finish reason" in check.detail


def test_check_replies_at_cap_required_finish_reason_fails_a_check_that_only_warns() -> (
    None
):
    levels = DEFAULT_LEVELS["replies_at_cap"].model_copy(
        update={"field_required": True}
    )
    replies = [reply(64, max_tokens=64, finish_reason=None) for _ in range(3)] + [
        reply(10, max_tokens=64, finish_reason=None) for _ in range(497)
    ]

    check = check_replies_at_cap(replies, levels)

    # 0.6% capped is a warning by itself.
    assert status_and_value(check) == (FAIL, approx(0.6))


def test_check_replies_at_cap_failure_stands_when_no_finish_reason_is_reported() -> (
    None
):
    replies = [reply(64, max_tokens=64, finish_reason=None) for _ in range(5)]

    assert check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"]).status == FAIL  # fmt: skip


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
    ],
)  # fmt: skip
def test_check_looping_replies_counts_capped_replies_that_repeat_themselves(
    tokens: float, compression_pct: float | None, loops: int
) -> None:
    replies = [reply(tokens, max_tokens=64, compression_pct=compression_pct)]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    # One reply of one: any loop is over the 0.5% that invalidates.
    assert status_and_value(check) == (FAIL if loops else OK, approx(100.0 * loops))


def test_check_looping_replies_capped_reply_with_no_compression_figure_is_not_reported() -> (
    None
):
    # It had no text to compress, or the file was written before the figure was: it cannot be called "not a loop".
    replies = [reply(64, max_tokens=64, compression_pct=None), reply(10, max_tokens=64)]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    assert status_and_value(check) == (NOT_REPORTED, approx(0))
    assert "1 of 1 capped replies carry no compression figure" in check.detail


def test_check_looping_replies_loop_among_unchecked_replies_still_fails() -> None:
    replies = [
        reply(64, max_tokens=64, compression_pct=None),
        reply(64, max_tokens=64, compression_pct=90.0),
    ]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    assert status_and_value(check) == (FAIL, approx(50.0))


def test_check_looping_replies_run_with_no_finish_reason_is_not_reported() -> None:
    # A reply the server cut at its own cap is not seen as capped, so it is not checked for a loop either.
    replies = [reply(10, max_tokens=64, finish_reason=None) for _ in range(5)]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    assert status_and_value(check) == (NOT_REPORTED, approx(0))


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
    levels = CheckLevels(flag_above=2, invalid_above=10)

    check = check_time_after_last_content([reply(end_s=10, content_end_s=content_end_s)], levels)  # fmt: skip

    assert status_and_value(check) == (status, approx(10 * (10 - content_end_s)))


def test_check_time_after_last_content_is_reported_and_not_graded_by_default() -> None:
    # Waiting runs to the end of the stream, so a stream held open already lowers the run's speed.
    rows = [reply(end_s=10, content_end_s=5)]

    check = check_time_after_last_content(rows, DEFAULT_LEVELS["time_after_last_content"])  # fmt: skip

    assert status_and_value(check) == (OK, approx(50))


def test_check_prompt_vs_recorded_grades_served_prompt_tokens_against_the_recording() -> (
    None
):
    replies = [
        reply(prompt_tokens=1015, recorded_input=1000),
        # Left out: the turn has no recorded prompt size to compare with.
        reply(prompt_tokens=5000, recorded_input=None),
    ]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert status_and_value(check) == (WARN, approx(1.5))


def test_check_prompt_vs_recorded_reply_with_no_prompt_count_adds_none() -> None:
    # A server that reports the count on a few replies must not pass on those alone.
    replies = [reply(prompt_tokens=1000, recorded_input=1000)] + [
        reply(prompt_tokens=None, recorded_input=1000) for _ in range(9)
    ]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert status_and_value(check) == (FAIL, approx(-90.0))
    assert "no prompt token count on 9 of 10 replies" in check.detail


def test_check_failed_requests_counts_failures_and_names_the_overflows() -> None:
    requests = [reply() for _ in range(98)] + [
        reply(failed=True),
        reply(failed=True, context_overflow=True, measured=False),
    ]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (FAIL, approx(2.0))
    assert "2 of 100 requests failed: 1 on context overflow" in check.detail


def test_check_failed_requests_reply_with_no_token_count_counts_as_failed() -> None:
    # It can be counted in no figure and graded by no check.
    requests = [reply() for _ in range(98)] + [no_usage_reply(), no_usage_reply()]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (FAIL, approx(2.0))
    assert "2 that succeeded with no token count" in check.detail


def test_check_failed_requests_one_reply_with_no_token_count_is_a_flag() -> None:
    # Under the 0.5% that flags failures, but it is a reply no other check can see.
    requests = [reply() for _ in range(999)] + [no_usage_reply()]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (WARN, approx(0.1))
    assert "in no other check" in check.detail


def test_check_failed_requests_few_failures_with_token_counts_on_every_reply_pass() -> (
    None
):
    requests = [reply() for _ in range(999)] + [reply(failed=True)]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (OK, approx(0.1))


def output_per_bin(tokens: list[float | None]) -> list[RequestRow]:
    """Replies sent for load: one is in flight through each 5-minute bin, and brings the given output tokens.

    Zero is a request that is in flight through its bin and gets nothing. None is a bin with no such request.
    """
    return [
        reply(count, start_s=300 * i, end_s=300 * (i + 1), measured=False)
        for i, count in enumerate(tokens)
        if count is not None
    ]


def first_measured_reply(lane: int, *, end_s: float) -> RequestRow:
    """A user's first measured reply, sent as measuring starts."""
    return replace(reply(1, start_s=0, end_s=end_s), lane=lane)


def collapse_check(rows: list[RequestRow], *, window_s: float) -> RunCheck:
    """The check on a run whose measuring time ended its window."""
    window = MeasuringWindow(start_ns=0, end_ns=round(window_s * S), ended_by="time")
    measured_replies = [row for row in rows if row.measured and row.replied]
    return check_throughput_collapse(
        rows, measured_replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )


def test_check_throughput_collapse_counts_bins_under_half_the_median() -> None:
    # Four 5-minute bins; the third carries a tenth of the others' tokens.
    rows = [
        *output_per_bin([3000, 3000, 300, 3000]),
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail


def reply_through_a_stall() -> tuple[RequestRow, dict[str, object]]:
    """One reply sent for load, 900 tokens over 20 minutes with nothing in the third 5 minutes: a chunk every
    second up to 600 s, then none until 901 s. With it, the gaps between its chunks as the file gives them."""
    gaps = [1000.0] * 599 + [301_000.0] + [1000.0] * 299
    return reply(900, start_s=0, end_s=1200, measured=False), {"value": gaps, "unit": "ms"}  # fmt: skip


def test_check_throughput_collapse_long_reply_does_not_lend_its_tokens_to_a_stall() -> (
    None
):
    long_reply, gaps = reply_through_a_stall()
    arrivals = OutputArrivals()
    arrivals.add(long_reply, gaps)
    rows = [long_reply, first_measured_reply(0, end_s=1)]
    window = MeasuringWindow(start_ns=0, end_ns=1200 * S, ended_by="time")

    check = check_throughput_collapse(
        rows, [rows[1]], window, DEFAULT_LEVELS["throughput_collapse"], arrivals=arrivals
    )  # fmt: skip

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail


def test_check_throughput_collapse_without_arrival_times_spreads_a_reply_over_its_length() -> (
    None
):
    # Rows that come from no file: the stall inside the long reply cannot be seen.
    long_reply, _ = reply_through_a_stall()

    check = collapse_check([long_reply, first_measured_reply(0, end_s=1)], window_s=1200)  # fmt: skip

    assert status_and_value(check) == (OK, 0)


@pytest.mark.parametrize(
    ("third_bin", "status", "low", "said"),
    [
        param(2100, OK, 0, "The lowest bin read 0.70 of the median, from 600 s", id="low-and-over-the-line"),
        param(300, WARN, 1, "The lowest bin read 0.10 of the median, from 600 s", id="under-the-line"),
    ],
)  # fmt: skip
def test_check_throughput_collapse_names_its_lowest_bin_and_when_it_began(
    third_bin: float, status: RunCheckStatus, low: int, said: str
) -> None:
    # A fault that takes a bin to 0.70 of the median raises no flag: the detail still shows it.
    rows = [
        *output_per_bin([3000, 3000, third_bin, 3000]),
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (status, low)
    assert said in check.detail


def users_per_bin(users: list[int], *, tokens_each: float = 1000) -> list[RequestRow]:
    """Replies sent for load: so many are in flight through each 5-minute bin, each bringing the same output."""
    return [
        reply(tokens_each, start_s=300 * i, end_s=300 * (i + 1), measured=False)
        for i, count in enumerate(users)
        for _ in range(count)
    ]


def test_check_throughput_collapse_bin_in_which_fewer_users_ask_is_not_low() -> None:
    # Three of four users sit in recorded pauses through the third bin. Its output is a quarter of the others',
    # and the one user who asks is served as fast as ever.
    rows = [*users_per_bin([4, 4, 1, 4]), first_measured_reply(0, end_s=1)]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (OK, 0)
    assert "The lowest bin read 1.00 of the median" in check.detail


def test_check_throughput_collapse_request_that_waits_for_its_first_token_counts_as_in_flight() -> (
    None
):
    # In the third bin a second request is in flight from start to end and gets its first token only after it:
    # the bin's output is the others', over twice the time in flight.
    waiting = replace(
        reply(1000, start_s=600, end_s=1200, measured=False),
        first_token_ns=900 * S,
    )
    rows = [
        *output_per_bin([1000, 1000, 1000, 1000]),
        waiting,
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "The lowest bin read 0.50 of the median, from 600 s" in check.detail


def test_check_throughput_collapse_failed_request_counts_as_in_flight() -> None:
    # A request that is in flight through the third bin and fails with no reply: the server was asked and gave
    # nothing for it.
    rows = [
        *output_per_bin([1000, 1000, 1000, 1000]),
        reply(start_s=600, end_s=900, measured=False, failed=True),
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)


@pytest.mark.parametrize(
    ("slow_bins", "status", "low"),
    [
        param([550], WARN, 1, id="one-bin-between-half-and-the-flag-line-flags"),
        param([650], OK, 0, id="one-bin-over-the-flag-line-passes"),
        param([550, 550, 550], WARN, 3, id="three-bins-between-half-and-the-flag-line-only-flag"),
        param([450, 450], WARN, 2, id="two-bins-under-half-flag"),
        param([450, 450, 450], FAIL, 3, id="three-bins-under-half-are-invalid"),
    ],
)  # fmt: skip
def test_check_throughput_collapse_flags_under_six_tenths_and_is_invalid_by_bins_under_half(
    slow_bins: list[float], status: RunCheckStatus, low: int
) -> None:
    rows = [
        *output_per_bin([1000] * 6 + slow_bins + [1000] * 3),
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=300 * (9 + len(slow_bins)))

    assert status_and_value(check) == (status, low)
    assert check.limits == "warn > 0 bins under 0.6 of the median, fail > 2 bins under half the median"  # fmt: skip


def test_check_throughput_collapse_settings_with_no_flag_level_do_not_flag_by_the_invalid_level() -> (
    None
):
    # Three bins between half and the flag line, and a settings file that states only when a run is invalid: the
    # invalid level counts bins under half, so it must not turn these three into a flag.
    rows = [
        *output_per_bin([1000] * 6 + [550] * 3 + [1000] * 3),
        first_measured_reply(0, end_s=1),
    ]
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")

    check = check_throughput_collapse(
        rows, [rows[-1]], window, CheckLevels(invalid_above=2)
    )

    assert status_and_value(check) == (OK, 3)
    assert check.limits == "fail > 2 bins under half the median"


def test_check_throughput_collapse_bin_with_no_request_in_flight_reads_as_nothing() -> (
    None
):
    # A run does not wait out idle time. So a bin with no request in flight held requests that were cut when the
    # run ended, as on a server that stopped for good, and left no row: it is the lowest bin, not one to leave out.
    rows = [
        *output_per_bin([1000, 1000, None, 1000]),
        first_measured_reply(0, end_s=1),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail
    assert "The lowest bin read 0.00 of the median, from 600 s" in check.detail
    assert "1 bin had no request in flight and read 0" in check.detail


def test_check_throughput_collapse_settings_with_no_invalid_level_only_flag() -> None:
    # Three bins under half, and a settings file that states only when to flag.
    rows = [
        *output_per_bin([1000] * 6 + [300] * 3 + [1000] * 3),
        first_measured_reply(0, end_s=1),
    ]
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")

    check = check_throughput_collapse(rows, [rows[-1]], window, CheckLevels(flag_above=0))  # fmt: skip

    assert status_and_value(check) == (WARN, 3)
    assert check.limits == "warn > 0 bins under 0.6 of the median"


def steady_reply(tokens: float, *, start_s: float, end_s: float) -> tuple[RequestRow, dict[str, object]]:  # fmt: skip
    """A reply sent for load whose chunks come once a second from its sending to half a second before its end.
    With it, the gaps between its chunks as the file gives them."""
    row = reply(tokens, start_s=start_s, end_s=end_s, content_end_s=end_s - 0.5, measured=False)  # fmt: skip
    return row, {"value": [1000.0] * round(end_s - start_s - 1), "unit": "ms"}


def test_check_throughput_collapse_with_arrival_times_bin_in_which_fewer_users_ask_is_not_low() -> (
    None
):
    # As a file gives it: four users write through each bin but the third, where one does, as fast as before.
    arrivals = OutputArrivals()
    rows = []
    for bin_index, users in enumerate([4, 4, 1, 4]):
        for _ in range(users):
            row, gaps = steady_reply(900, start_s=300 * bin_index, end_s=300 * (bin_index + 1))  # fmt: skip
            arrivals.add(row, gaps)
            rows.append(row)
    rows.append(first_measured_reply(0, end_s=1))
    window = MeasuringWindow(start_ns=0, end_ns=1200 * S, ended_by="time")

    check = check_throughput_collapse(
        rows, [rows[-1]], window, DEFAULT_LEVELS["throughput_collapse"], arrivals=arrivals
    )  # fmt: skip

    assert status_and_value(check) == (OK, 0)
    assert "The lowest bin read 1.00 of the median" in check.detail


def test_check_throughput_collapse_with_arrival_times_request_that_gets_nothing_makes_its_bin_low() -> (
    None
):
    # One user writes through every bin. In the third a second request is in flight and gets nothing in it.
    arrivals = OutputArrivals()
    rows = []
    for bin_index in range(4):
        row, gaps = steady_reply(900, start_s=300 * bin_index, end_s=300 * (bin_index + 1))  # fmt: skip
        arrivals.add(row, gaps)
        rows.append(row)
    rows.append(reply(start_s=600, end_s=900, measured=False, failed=True))
    rows.append(first_measured_reply(0, end_s=1))
    window = MeasuringWindow(start_ns=0, end_ns=1200 * S, ended_by="time")

    check = check_throughput_collapse(
        rows, [rows[-1]], window, DEFAULT_LEVELS["throughput_collapse"], arrivals=arrivals
    )  # fmt: skip

    assert status_and_value(check) == (WARN, 1)
    assert "The lowest bin read 0.50 of the median, from 600 s" in check.detail


def test_check_throughput_collapse_slow_bins_before_every_user_has_a_measured_reply_are_not_counted() -> (
    None
):
    # As on a real run: users lost their cached history in the held start, and the server read it again first.
    rows = [
        *output_per_bin([50, 90, 350, *[1000] * 9]),
        first_measured_reply(0, end_s=530),
        first_measured_reply(1, end_s=900),
    ]

    check = collapse_check(rows, window_s=3600)

    assert status_and_value(check) == (OK, 0)
    assert "0 of 9 bins" in check.detail
    assert "900 s of measuring were left out" in check.detail


def test_check_throughput_collapse_export_whose_rows_name_no_user_has_nothing_left_out() -> (
    None
):
    # An older export: its users cannot be told apart, so the check counts every bin, as it did before.
    rows = [
        replace(row, lane=None)
        for row in [
            *output_per_bin([50, 90, 350, *[1000] * 9]),
            first_measured_reply(0, end_s=5),
            first_measured_reply(1, end_s=900),
        ]
    ]

    check = collapse_check(rows, window_s=3600)

    assert status_and_value(check) == (FAIL, 3)
    assert "3 of 12 bins" in check.detail
    assert "left out" not in check.detail


def test_check_throughput_collapse_slow_bins_after_every_user_has_a_measured_reply_still_fail() -> (
    None
):
    rows = [
        *output_per_bin([50, 90, 1000, 1000, 100, 100, 100, *[1000] * 5]),
        first_measured_reply(0, end_s=530),
        first_measured_reply(1, end_s=600),
    ]

    check = collapse_check(rows, window_s=3600)

    assert status_and_value(check) == (FAIL, 3)
    assert "3 of 10 bins" in check.detail


def test_check_throughput_collapse_first_reply_that_ends_forty_minutes_in_leaves_out_only_fifteen() -> (
    None
):
    # The three bins from minute 20 are slow.
    rows = [
        *output_per_bin([1000, 1000, 1000, 1000, 100, 100, 100, *[1000] * 5]),
        first_measured_reply(0, end_s=5),
        first_measured_reply(1, end_s=2400),
    ]

    check = collapse_check(rows, window_s=3600)

    assert status_and_value(check) == (FAIL, 3)
    assert "3 of 9 bins" in check.detail


def test_check_throughput_collapse_user_with_no_measured_reply_leaves_out_fifteen_minutes() -> (
    None
):
    rows = [
        *output_per_bin([50, 90, 350, *[1000] * 9]),
        first_measured_reply(0, end_s=5),
        replace(reply(failed=True, start_s=0, end_s=3000), lane=1),
    ]

    check = collapse_check(rows, window_s=3600)

    assert status_and_value(check) == (OK, 0)
    assert "0 of 9 bins" in check.detail


def test_check_throughput_collapse_first_bin_counts_when_first_replies_end_within_seconds() -> (
    None
):
    rows = [
        *output_per_bin([100, 1000, 1000, 1000]),
        first_measured_reply(0, end_s=2),
        first_measured_reply(1, end_s=4),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail
    assert "4 s of measuring were left out" in check.detail


@pytest.mark.parametrize(
    ("first_reply_ends_s", "status", "bins"),
    [
        param(450, WARN, 4, id="half-the-bin-left-is-counted"),
        param(451, OK, 3, id="under-half-the-bin-left-is-not-counted"),
    ],
)  # fmt: skip
def test_check_throughput_collapse_bin_partly_inside_the_settling_time_counts_with_half_of_it_left(
    first_reply_ends_s: float, status: RunCheckStatus, bins: int
) -> None:
    # The second bin is slow from end to end.
    rows = [
        *output_per_bin([100, 100, 1000, 1000, 1000]),
        first_measured_reply(0, end_s=first_reply_ends_s),
    ]

    check = collapse_check(rows, window_s=1500)

    assert check.status == status
    assert f"of {bins} bins" in check.detail
    # The first bin is all settling time; the second is counted only with half of it left.
    not_counted = "1 of the 5 bins kept under half its time" if bins == 4 else "2 of the 5 bins kept under half their time"  # fmt: skip
    assert not_counted in check.detail


def test_check_throughput_collapse_bin_partly_inside_the_settling_time_is_taken_over_the_rest_of_it() -> (
    None
):
    # Nothing arrives in the second bin until the first measured reply ends, halfway through it. Over the whole
    # bin that is 400 tokens against the 1,000 of the others; over its second half it is their rate, less a fifth.
    rows = [
        reply(400, start_s=450, end_s=600, measured=False),
        *output_per_bin([None, None, 1000, 1000, 1000]),
        first_measured_reply(0, end_s=450),
    ]

    check = collapse_check(rows, window_s=1500)

    assert status_and_value(check) == (OK, 0)
    assert "0 of 4 bins" in check.detail


def rows_measured_10_minutes_after_the_first_replies() -> list[RequestRow]:
    """Two users whose first replies were back at 0 s; measuring runs from 600 s to 1,800 s. User 1's first
    measured reply is an ordinary long one, from 600 s to 1,100 s."""
    steady = [reply(1000, start_s=600 + 300 * i, end_s=900 + 300 * i) for i in range(4)]
    early = [reply(100, start_s=10, end_s=20, measured=False), replace(reply(100, start_s=100, end_s=110, measured=False), lane=1)]  # fmt: skip
    return [*early, *steady, replace(reply(1000, start_s=600, end_s=1100), lane=1)]


def test_check_throughput_collapse_settling_is_counted_from_the_first_replies_when_the_run_gives_them() -> (
    None
):
    # Both users had replies in the 10 minutes before measuring: neither is settling when it starts.
    window = MeasuringWindow(start_ns=600 * S, end_ns=1800 * S, ended_by="time")
    rows = rows_measured_10_minutes_after_the_first_replies()
    measured = [row for row in rows if row.measured]

    check = check_throughput_collapse(rows, measured, window, DEFAULT_LEVELS["throughput_collapse"], first_replies_ns=0)  # fmt: skip

    assert "of 4 bins" in check.detail
    assert "left out" not in check.detail


def test_check_throughput_collapse_export_without_the_first_replies_leaves_out_the_first_measured_reply() -> (
    None
):
    # An older export: all the check knows is each user's first measured reply, so user 1's is left out.
    window = MeasuringWindow(start_ns=600 * S, end_ns=1800 * S, ended_by="time")
    rows = rows_measured_10_minutes_after_the_first_replies()
    measured = [row for row in rows if row.measured]

    check = check_throughput_collapse(rows, measured, window, DEFAULT_LEVELS["throughput_collapse"])  # fmt: skip

    assert "left out" in check.detail


def test_check_throughput_collapse_user_that_sends_late_after_a_recorded_pause_leaves_out_only_its_own_reply() -> (
    None
):
    # As on a real run: 127 of 128 users had a first measured reply within minutes; the last one's recording paused,
    # its first measured request went out at 575 s and was answered in 5 s. The first bin is slow and must count.
    late = replace(reply(1, start_s=575, end_s=580), lane=1)
    rows = [*output_per_bin([100, 1000, 1000, 1000]), first_measured_reply(0, end_s=2), late]  # fmt: skip

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail
    assert "7 s of measuring were left out" in check.detail
    # Every user had a measured reply, so the detail does not speak of one that had none.
    assert "no reply" not in check.detail


def test_check_throughput_collapse_user_refused_for_length_on_every_request_does_not_leave_out_fifteen_minutes() -> (
    None
):
    # A server with too short a context refuses one user all hour. A refusal is no wait for a reply.
    refused = [
        replace(reply(failed=True, start_s=60 * i, end_s=60 * i + 1), lane=1, context_overflow=True)
        for i in range(20)
    ]  # fmt: skip
    rows = [*output_per_bin([100, 1000, 1000, 1000]), first_measured_reply(0, end_s=2), *refused]  # fmt: skip

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (WARN, 1)
    assert "1 of 4 bins" in check.detail


def test_check_throughput_collapse_bin_with_two_stretches_of_settling_is_taken_over_what_is_left_of_it() -> (
    None
):
    # Two users' first measured replies are on their way in the second bin, for 100 s and for 50 s. Tokens come only
    # in the 150 s between and after them, at the other bins' rate: over what is left of the bin, it is not slow.
    rows = [
        reply(200, start_s=400, end_s=500, measured=False),
        reply(100, start_s=550, end_s=600, measured=False),
        *output_per_bin([600, None, 600, 600, 600]),
        replace(reply(1, start_s=300, end_s=400), lane=0),
        replace(reply(1, start_s=500, end_s=550), lane=1),
        # Two more users send as measuring starts, so half the users are at work from the first second.
        first_measured_reply(2, end_s=1),
        first_measured_reply(3, end_s=1),
    ]

    check = collapse_check(rows, window_s=1500)

    assert status_and_value(check) == (OK, 0)
    assert "0 of 5 bins" in check.detail
    assert "151 s of measuring were left out" in check.detail


def test_check_throughput_collapse_time_before_half_the_users_have_sent_a_measured_request_is_left_out() -> (
    None
):
    # Four users: one sends as measuring starts, the others after recorded pauses of 200, 400 and 550 s, each
    # answered in a second. With one user in four at work the first bin's output is low, and that is no collapse.
    late = [replace(reply(1, start_s=at, end_s=at + 1), lane=lane) for lane, at in ((1, 200), (2, 400), (3, 550))]  # fmt: skip
    rows = [*output_per_bin([300, 1000, 1000, 1000]), first_measured_reply(0, end_s=1), *late]  # fmt: skip

    check = collapse_check(rows, window_s=1200)

    # Half the users have sent by 200 s; under half of the first bin is left after that, so it is not counted.
    assert status_and_value(check) == (OK, 0)
    assert "0 of 3 bins" in check.detail
    assert "1 of the 4 bins kept under half its time" in check.detail


def test_check_throughput_collapse_settling_time_of_a_short_run_does_not_pass_its_bins() -> (
    None
):
    # A run cut after 12 minutes, with a user that never got a measured reply: two bins, 600 s, and no more than
    # that can have been left out.
    rows = [
        *output_per_bin([1000, 1000]),
        first_measured_reply(0, end_s=1),
        replace(reply(failed=True, start_s=0, end_s=700), lane=1),
    ]

    check = collapse_check(rows, window_s=720)

    assert status_and_value(check) == (NOT_APPLICABLE, None)
    assert "The first 600 s of measuring were left out, all the check may leave out: some user had sent" in check.detail  # fmt: skip


def test_check_throughput_collapse_under_two_bins_left_after_the_settling_time_is_not_applicable() -> (
    None
):
    rows = [
        *output_per_bin([100, 100, 100, 1000]),
        first_measured_reply(0, end_s=800),
    ]

    check = collapse_check(rows, window_s=1200)

    assert status_and_value(check) == (NOT_APPLICABLE, None)
    assert "Under two 5-minute bins were left to count" in check.detail
    assert "800 s of measuring were left out" in check.detail


def test_check_throughput_collapse_run_that_ended_by_slices_bins_between_measured_starts() -> (
    None
):
    # A request in each bin after the first reply has come, as a run has: it does not wait out idle time.
    replies = [
        reply(start_s=0, end_s=10),
        reply(start_s=100, end_s=110),
        reply(start_s=350, end_s=360),
        reply(start_s=650, end_s=660),
    ]
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="slices")

    check = check_throughput_collapse(
        replies, replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )

    # Two bins between the first measured start and the last, not the twelve of the window.
    assert "of 2 bins" in check.detail


def test_check_throughput_collapse_run_that_ended_by_slices_leaves_out_the_settling_time_too() -> (
    None
):
    # The user's first measured reply takes the first two of five bins, and carries few tokens.
    replies = [reply(20, start_s=0, end_s=600)] + [
        reply(1000, start_s=300 * i, end_s=300 * (i + 1)) for i in range(2, 6)
    ]
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="slices")

    check = check_throughput_collapse(
        replies, replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )

    assert status_and_value(check) == (OK, 0)
    assert "0 of 3 bins" in check.detail


def test_check_throughput_collapse_run_that_was_cancelled_bins_its_window() -> None:
    # As on a real run interrupted 600.7 s into measuring: its last measured request started 3 s before that.
    rows = [
        *output_per_bin([3000, 3000]),
        first_measured_reply(0, end_s=1),
        reply(1, start_s=597, end_s=600),
    ]
    window = MeasuringWindow(start_ns=0, end_ns=round(600.7 * S), ended_by="cancel")
    measured_replies = [row for row in rows if row.measured]

    check = check_throughput_collapse(
        rows, measured_replies, window, DEFAULT_LEVELS["throughput_collapse"]
    )

    # The window's two bins. Between the measured starts there is one, which would read as measuring under two.
    assert status_and_value(check) == (OK, 0)
    assert "0 of 2 bins" in check.detail


@pytest.mark.parametrize(
    ("window_s", "bins"),
    [
        # A real 60-minute run measured 3,599.9993 s by the wall clock.
        param(3599.9993, 12, id="an-hour-a-millisecond-short"),
        param(3600.0, 12, id="an-hour"),
        param(3598.0, 11, id="two-seconds-short"),
    ],
)  # fmt: skip
def test_check_throughput_collapse_counts_the_last_bin_of_the_window(
    window_s: float, bins: int
) -> None:
    rows = [*output_per_bin([3000] * 12), first_measured_reply(0, end_s=1)]

    check = collapse_check(rows, window_s=window_s)

    assert f"of {bins} bins" in check.detail


def test_check_throughput_collapse_under_two_bins_is_not_applicable() -> None:
    replies = [reply(start_s=0, end_s=10), reply(start_s=500, end_s=510)]

    check = check_throughput_collapse(
        replies, replies, None, DEFAULT_LEVELS["throughput_collapse"]
    )

    assert status_and_value(check) == (NOT_APPLICABLE, None)
    # The levels read the same as on a run that was graded.
    assert check.limits == "warn > 0 bins under 0.6 of the median, fail > 2 bins under half the median"  # fmt: skip


@pytest.mark.parametrize(
    ("longest_after_first_s", "status"),
    [
        param(300.0, OK, id="five-minutes-is-ok"),
        param(300.5, WARN, id="over-five-minutes-flags"),
        param(600.0, WARN, id="ten-minutes-flags"),
        param(600.5, FAIL, id="over-ten-minutes-is-invalid"),
        param(None, NOT_APPLICABLE, id="no-second-request"),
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


def test_check_first_token_wait_says_when_the_longest_wait_is_many_requests_with_no_first_token() -> (
    None
):
    # As on a real run: 184 refusals in a row of one user, 0.3 s each, read as "the longest wait, 56 s".
    waits = FirstTokenWaits(
        longest_after_first_s=56.2,
        longest_after_first_requests_without_first_token=184,
    )

    check = check_first_token_wait(waits, DEFAULT_LEVELS["first_token_wait"])

    assert (
        "That wait is not one request's: 184 requests of one user in a row got no first token"
        in check.detail
    )


def test_check_first_token_wait_one_request_with_no_first_token_is_said_to_wait_to_the_next_one() -> (
    None
):
    waits = FirstTokenWaits(
        longest_after_first_s=720.0,
        longest_after_first_requests_without_first_token=1,
        over_flag=1,
        over_invalid=1,
    )

    check = check_first_token_wait(waits, DEFAULT_LEVELS["first_token_wait"])

    assert "The request that waited got no first token" in check.detail


def ten_minute_wait(
    reply_tokens: float | None,
    reply_s: float | None,
    tokens_per_second: float | None = None,
) -> RunCheck:
    """The check on a run whose longest wait was 604.9 s, for a reply of the given tokens and time."""
    waits = FirstTokenWaits(
        longest_after_first_s=604.9,
        longest_after_first_reply_tokens=reply_tokens,
        longest_after_first_reply_s=reply_s,
        over_flag=1,
        over_invalid=1,
    )
    return check_first_token_wait(
        waits, DEFAULT_LEVELS["first_token_wait"], tokens_per_second=tokens_per_second
    )


def test_check_first_token_wait_whole_reply_that_takes_as_long_to_write_as_the_wait_accounts_for_it() -> (
    None
):
    # As on a real run: 6,547 tokens at 7 tokens/s is over 15 minutes of writing, behind a 10-minute wait.
    check = ten_minute_wait(reply_tokens=6547, reply_s=0.2, tokens_per_second=7)

    assert "writing it takes about 935 s, which accounts for the wait" in check.detail
    assert "an engine build that streams such replies would not show it" in check.detail


def test_check_first_token_wait_whole_reply_that_takes_half_the_wait_to_write_leaves_the_rest_unexplained() -> (
    None
):
    # 330 s of writing behind a 605 s wait: streaming would still show a wait of over four minutes.
    check = ten_minute_wait(reply_tokens=3300, reply_s=0.2, tokens_per_second=10)

    assert "writing it takes about 330 s, which leaves about 275 s of the wait that writing does not explain" in check.detail  # fmt: skip


def test_check_first_token_wait_slow_runs_speed_is_shown_to_a_decimal() -> None:
    check = ten_minute_wait(reply_tokens=300, reply_s=0.02, tokens_per_second=0.3)

    assert "At this run's 0.3 tokens/s" in check.detail


def test_check_first_token_wait_whole_reply_written_in_seconds_does_not_explain_a_long_wait() -> (
    None
):
    # As on another: the server stood still for minutes, then sent a reply whole that takes 11 s to write.
    check = ten_minute_wait(reply_tokens=4924, reply_s=0.2, tokens_per_second=440)

    assert "writing it takes about 11 s, which leaves about 594 s of the wait that writing does not explain" in check.detail  # fmt: skip
    assert "would not show" not in check.detail


def test_check_first_token_wait_says_when_the_reply_after_the_longest_wait_arrived_whole() -> (
    None
):
    # As on a real run: the server sent a 6,547-token tool call only once it had generated all of it.
    check = ten_minute_wait(reply_tokens=6547, reply_s=0.2)

    assert "carried 6,547 output tokens and took 200 ms from its first token to its end." in check.detail  # fmt: skip
    assert "That reply arrived whole, so the server had generated it before sending anything." in check.detail  # fmt: skip
    # With no reply streamed in the run there is no speed to set the wait against.
    assert "writing it takes" not in check.detail
    # Nothing reached the user for that long, so the wait fails as before.
    assert status_and_value(check) == (FAIL, approx(604.9))


def test_check_first_token_wait_reply_streamed_after_the_longest_wait_is_not_called_whole() -> (
    None
):
    check = ten_minute_wait(reply_tokens=6547, reply_s=131.0)

    assert "carried 6,547 output tokens and took 131.0 s from its first token to its end." in check.detail  # fmt: skip
    assert "arrived whole" not in check.detail
    assert status_and_value(check) == (FAIL, approx(604.9))


def test_check_first_token_wait_fast_streamed_reply_after_a_real_stall_is_not_called_whole() -> (
    None
):
    # 300 tokens in 0.67 s is 450 tokens/s: a fast server streaming, not a reply held back.
    check = ten_minute_wait(reply_tokens=300, reply_s=0.67)

    assert "arrived whole" not in check.detail


def test_check_first_token_wait_short_reply_is_not_called_whole() -> None:
    # A few tokens end within a second of the first however they are sent.
    check = ten_minute_wait(reply_tokens=12, reply_s=0.2)

    assert "carried 12 output tokens and took 200 ms" in check.detail
    assert "arrived whole" not in check.detail


def test_check_first_token_wait_longest_wait_with_no_reply_says_nothing_of_one() -> (
    None
):
    check = ten_minute_wait(reply_tokens=None, reply_s=None)

    assert check.detail.endswith("1 past the fail level.")
    assert status_and_value(check) == (FAIL, approx(604.9))


def test_check_first_token_wait_export_that_names_no_lane_is_not_applicable() -> None:
    assert (
        check_first_token_wait(None, DEFAULT_LEVELS["first_token_wait"]).status
        == NOT_APPLICABLE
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


def turn(index: int, *, cached: float | None, prompt: int, start_s: float | None = None, conversation: str = "main", **fields: object) -> RequestRow:  # fmt: skip
    """One turn of a conversation whose prompt grows with each turn, sent ten seconds after the one before."""
    start_s = 10.0 * index if start_s is None else start_s
    return reply(start_s=start_s, end_s=start_s + 5, conversation_id=conversation, turn_index=index, recorded_input=prompt, cached_tokens=cached, **fields)  # fmt: skip


CACHE_LEVELS = DEFAULT_LEVELS["cache_misses"]


@pytest.mark.parametrize(
    ("cached", "status", "value"),
    [
        param([0, 10_000, 20_000, 30_000], OK, 0.0, id="each-turn-finds-the-one-before-in-the-cache"),
        param([0, 0, 0, 0], WARN, 100.0, id="cache-lost-on-every-turn"),
        param([0, 10_000, 9_999, 30_000], WARN, approx(100 / 3), id="under-half-the-turn-before-is-a-miss"),
    ],
)  # fmt: skip
def test_check_cache_misses_grades_the_follow_on_turns(cached: list[float], status: RunCheckStatus, value: float) -> None:  # fmt: skip
    rows = [turn(i, cached=c, prompt=10_000 * (i + 1)) for i, c in enumerate(cached)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert status_and_value(check) == (status, value)


def test_check_cache_misses_users_first_request_is_no_follow_on_turn() -> None:
    # The user enters the session at turn 7: the server has never seen that history, and no check should say so.
    rows = [turn(7, cached=0, prompt=80_000), turn(8, cached=80_000, prompt=90_000)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert status_and_value(check) == (OK, 0.0)
    assert "0 of 1 follow-on turns" in check.detail


def test_check_cache_misses_turn_whose_history_was_rewritten_is_no_follow_on_turn() -> (
    None
):
    rows = [turn(0, cached=0, prompt=50_000), turn(1, cached=0, prompt=20_000)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert check.status == NOT_APPLICABLE


def test_check_cache_misses_turn_another_user_sent_before_is_no_follow_on_turn() -> (
    None
):
    rows = [replace(turn(0, cached=0, prompt=10_000), lane=1), turn(1, cached=0, prompt=20_000)]  # fmt: skip

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert check.status == NOT_APPLICABLE


def test_check_cache_misses_turn_after_a_failed_one_is_no_follow_on_turn() -> None:
    failed = replace(turn(0, cached=None, prompt=10_000), failed=True, replied=False)
    rows = [failed, turn(1, cached=0, prompt=20_000)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert check.status == NOT_APPLICABLE


def test_check_cache_misses_count_left_out_by_a_server_that_gives_it_is_a_count_of_zero() -> (
    None
):
    # As an SGLang build does: the turn that found nothing in the cache carries no count at all.
    cached = [None, 10_000, None, 30_000]
    rows = [turn(i, cached=c, prompt=10_000 * (i + 1)) for i, c in enumerate(cached)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert status_and_value(check) == (WARN, approx(100 / 3))


def test_check_cache_misses_server_that_reports_no_cached_tokens_is_not_reported() -> (
    None
):
    rows = [turn(i, cached=None, prompt=10_000 * (i + 1)) for i in range(3)]

    check = check_cache_misses(rows, None, CACHE_LEVELS)

    assert check.status == NOT_REPORTED
    assert "reported no cached tokens" in check.detail


def test_check_cache_misses_counts_the_turns_sent_inside_the_window() -> None:
    # The miss at 10 s is before measuring; the turn before it still makes the one at 20 s a follow-on turn.
    window = MeasuringWindow(start_ns=15 * S, end_ns=100 * S, ended_by="time")
    rows = [
        turn(0, cached=0, prompt=10_000),
        turn(1, cached=0, prompt=20_000),
        turn(2, cached=20_000, prompt=30_000),
    ]

    check = check_cache_misses(rows, window, CACHE_LEVELS)

    assert status_and_value(check) == (OK, 0.0)
    assert "0 of 1 follow-on turns" in check.detail


@pytest.mark.parametrize(
    ("sent_at_s", "says"),
    [
        param([100, 200], "All of them were sent before measuring started.", id="both-before"),
        param([100, 2000], " 1 of them was sent before measuring started.", id="one-of-two-before"),
        param([2000, 3000], None, id="both-while-measuring"),
    ],
)  # fmt: skip
def test_request_checks_long_waits_sent_before_measuring_are_named_and_still_flag(
    sent_at_s: list[int], says: str | None
) -> None:
    window = MeasuringWindow(start_ns=600 * S, end_ns=4200 * S, ended_by="time")
    rows = [reply(start_s=0, end_s=1, measured=False)]
    rows += [
        replace(reply(start_s=s, end_s=s + 410), first_token_ns=(s + 400) * S)
        for s in sent_at_s
    ]
    waits = first_token_waits(rows, window, DEFAULT_LEVELS["first_token_wait"])

    checks = {c.name: c for c in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=waits)}  # fmt: skip

    check = checks["first_token_wait"]
    assert status_and_value(check) == (WARN, 400)
    assert ("before measuring started" in check.detail) is (says is not None)
    assert says is None or says in check.detail


MODELS = ("deepseek-v4.1-flash-1017", "ergo", "kimi-k3.1-pro")


def model_levels(model: str = "kimi-k3.1-pro") -> dict[str, CheckLevels]:
    return levels_for(load_model_settings(AGENTPERF_V2.model_settings_dir, model))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    ("left_out", "check_name"),
    [
        param("reasoning_tokens", "reasoning_share", id="reasoning-tokens"),
        param("prompt_tokens", "prompt_vs_recorded", id="prompt-tokens"),
        param("finish_reason", "tool_call_share", id="finish-reasons-for-tool-calls"),
        param("finish_reason", "replies_at_cap", id="finish-reasons-for-the-caps"),
        param("cached_tokens", "cache_misses", id="cached-tokens"),
    ],
)  # fmt: skip
def test_request_checks_field_the_server_leaves_out_fails_the_run_on_every_model(
    model: str, left_out: str, check_name: str
) -> None:
    whole = {"reasoning_tokens": 60, "prompt_tokens": 10_000, "finish_reason": "tool_calls", "cached_tokens": 10_000}  # fmt: skip

    def status(fields: dict[str, object], levels: dict[str, CheckLevels]) -> RunCheckStatus:  # fmt: skip
        fields = dict(fields)
        cached = fields.pop("cached_tokens")
        rows = [turn(i, cached=cached, prompt=10_000, **fields) for i in range(10)]
        checks = request_checks(rows, None, levels, waits=None)
        return next(check.status for check in checks if check.name == check_name)

    levels = model_levels(model)
    assert status(whole, levels) == OK
    assert status(whole | {left_out: None}, levels) == FAIL
    assert status(whole | {left_out: None}, without_requiring(levels, CHECKS_THAT_READ)) == NOT_REPORTED  # fmt: skip


def capped_replies(cut: int, reason: str | None, of: int = 10_000) -> list[RequestRow]:
    """Replies the server cut below the cap that was sent, and the rest, which ended in a tool call."""
    return [reply(10, max_tokens=64, finish_reason=reason if i < cut else "tool_calls") for i in range(of)]  # fmt: skip


def test_reply_checks_one_reply_without_a_finish_reason_flags_nothing() -> None:
    checks = reply_checks(capped_replies(1, None), model_levels(), "replies")

    reading_it = [c for c in checks if c.name in ("replies_at_cap", "output_in_capped_replies", "looping_replies", "tool_call_share")]  # fmt: skip
    assert [c.status for c in reading_it] == [OK] * 4


@pytest.mark.parametrize("reason", ["length", None])
def test_check_replies_at_cap_leaving_out_the_reason_does_not_hide_the_replies_it_cut(
    reason: str | None,
) -> None:
    # 0.5% of replies: within what may lack a reason, and twice Kimi's limit on capped replies.
    check = check_replies_at_cap(capped_replies(50, reason), model_levels()["replies_at_cap"])  # fmt: skip

    assert status_and_value(check) == (FAIL, approx(0.5))


def test_reply_checks_over_half_a_percent_without_a_finish_reason_fails() -> None:
    checks = {c.name: c.status for c in reply_checks(capped_replies(51, None), model_levels(), "replies")}  # fmt: skip

    assert checks["replies_at_cap"] == FAIL


def test_request_checks_one_request_refused_as_too_long_makes_the_run_invalid() -> None:
    # Under the 0.5% at which failed requests flag, and far under the 1% at which they fail.
    rows = [reply(100, recorded_output=100) for _ in range(999)]
    rows.append(replace(reply(failed=True), context_overflow=True))

    checks = {
        check.name: check
        for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)
    }

    assert status_and_value(checks["length_refusals"]) == (FAIL, 1)
    assert "1 of 1,000 requests were refused" in checks["length_refusals"].detail
    assert checks["failed_requests"].status == OK


def test_request_checks_request_that_failed_another_way_is_no_length_refusal() -> None:
    rows = [reply(100, recorded_output=100), reply(failed=True)]

    checks = {
        check.name: check
        for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)
    }

    assert status_and_value(checks["length_refusals"]) == (OK, 0)


def test_request_checks_length_refusal_sent_past_a_slice_counts() -> None:
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [
        reply(100, start_s=10, end_s=20, recorded_output=100),
        replace(reply(failed=True, start_s=30, end_s=31, measured=False), context_overflow=True),
    ]  # fmt: skip

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert verdict["length_refusals"].status == FAIL


def test_request_checks_request_the_client_cancelled_is_a_failed_request() -> None:
    # Only --request-cancellation-rate writes such a row, and its error marks it failed.
    rows = [reply(100, recorded_output=100), reply(failed=True)]

    checks = {
        check.name: check
        for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)
    }

    assert checks["failed_requests"].value == approx(50)


def test_request_checks_cancelled_run_says_which_users_completed_a_measured_request() -> (
    None
):
    # Interrupted 42 s into measuring, before user 1 had a measured reply.
    loop_run = LoopRun(
        lanes=2,
        window=MeasuringWindow(start_ns=0, end_ns=42 * S, ended_by="cancel"),
        slice_turns=[8, 7],
        slice_turns_before_measuring=[1, 1],
    )
    rows = [reply(start_s=1, end_s=5), reply(start_s=6, end_s=9)]

    checks = {
        check.name: check
        for check in request_checks(rows, loop_run, DEFAULT_LEVELS, waits=None)
    }

    assert status_and_value(checks["completion"]) == (FAIL, 1)
    assert "1 of 2 users" in checks["completion"].detail
    assert "Without one: user 1." in checks["completion"].detail
    assert checks["throughput_collapse"].detail == "Measuring lasted under two 5-minute bins."  # fmt: skip


def test_request_checks_grade_replies_sent_past_slices_while_measuring() -> None:
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [
        reply(100, start_s=200, end_s=210, recorded_output=100),
        # Sent past its lane's slice, and three times the recorded length: the verdict sees it.
        reply(300, start_s=300, end_s=310, recorded_output=100, measured=False),
    ]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip
    slices = {check.name: check for check in slice_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS)}  # fmt: skip

    assert status_and_value(verdict["output_vs_recorded"]) == (FAIL, approx(100))
    assert status_and_value(slices["output_vs_recorded"]) == (OK, approx(0))


def test_request_checks_leave_out_requests_not_in_flight_inside_the_window() -> None:
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [
        # Ended before measuring started, and sent after it ended.
        reply(900, start_s=0, end_s=90, recorded_output=100, measured=False),
        reply(900, start_s=1001, end_s=1100, recorded_output=100, measured=False),
        reply(100, start_s=200, end_s=210, recorded_output=100),
    ]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert verdict["output_vs_recorded"].value == approx(0)


def test_request_checks_grade_a_reply_in_flight_when_measuring_starts() -> None:
    # Pooled speed counts its waiting inside the window, so the checks look at it too.
    window = MeasuringWindow(start_ns=100 * S, end_ns=1000 * S, ended_by="time")
    rows = [reply(300, start_s=50, end_s=150, recorded_output=100, measured=False)]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert status_and_value(verdict["output_vs_recorded"]) == (FAIL, approx(200))


def test_request_checks_looping_reply_sent_past_a_slice_is_counted() -> None:
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [reply(64, max_tokens=64, compression_pct=95.0, measured=False)] + [
        reply(10, max_tokens=64) for _ in range(9)
    ]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip
    slices = {check.name: check for check in slice_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS)}  # fmt: skip

    assert status_and_value(verdict["looping_replies"]) == (FAIL, approx(10))
    assert slices["looping_replies"].value == approx(0)


def test_request_checks_user_that_completes_only_a_request_past_its_slice_has_completed_one() -> (
    None
):
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    loop_run = LoopRun(
        lanes=1, window=window, slice_turns=[3], slice_turns_before_measuring=[1]
    )
    rows = [reply(start_s=10, end_s=20, measured=False)]

    verdict = {check.name: check for check in request_checks(rows, loop_run, DEFAULT_LEVELS, waits=None)}  # fmt: skip
    slices = {check.name: check for check in slice_checks(rows, loop_run, DEFAULT_LEVELS)}  # fmt: skip

    assert status_and_value(verdict["completion"]) == (OK, 0)
    assert status_and_value(slices["completion"]) == (FAIL, 1)


def test_request_checks_reply_sent_while_measuring_and_ended_after_it_stopped_completes_a_request() -> (
    None
):
    # Left to finish when measuring stops, and counted by every other check and by both axes.
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [reply(start_s=900, end_s=1100, measured=False)]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert status_and_value(verdict["completion"]) == (OK, 0)


def test_request_checks_reply_sent_after_measuring_stopped_completes_none() -> None:
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [reply(start_s=1001, end_s=1100, measured=False)]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert status_and_value(verdict["completion"]) == (FAIL, 1)


def test_request_checks_replies_in_flight_with_no_token_count_are_not_reported() -> (
    None
):
    # Sent past a slice, by a server that reports no token usage.
    window = MeasuringWindow(start_ns=0, end_ns=1000 * S, ended_by="time")
    rows = [replace(no_usage_reply(), measured=False)]

    verdict = {check.name: check for check in request_checks(rows, LoopRun(lanes=1, window=window), DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert verdict["output_vs_recorded"].status == NOT_REPORTED
    assert "on the 1 replies in flight while measuring" in verdict["output_vs_recorded"].detail  # fmt: skip
    assert verdict["throughput_collapse"].status == NOT_REPORTED


def test_request_checks_export_with_no_window_grades_its_measured_replies() -> None:
    rows = [
        reply(100, recorded_output=100),
        reply(900, recorded_output=100, measured=False),
    ]

    verdict = {check.name: check for check in request_checks(rows, None, DEFAULT_LEVELS, waits=None)}  # fmt: skip

    assert status_and_value(verdict["output_vs_recorded"]) == (OK, approx(0))
    assert verdict["completion"].status == NOT_APPLICABLE


def test_slice_checks_run_that_never_measured_has_none() -> None:
    assert slice_checks([reply()], None, DEFAULT_LEVELS) == []


def test_records_missing_check_fails_the_run() -> None:
    check = records_missing_check("The per-request file is missing.")

    assert (check.name, check.status) == ("request_records", FAIL)


def test_score_export_run_that_wrote_no_requests_file_is_graded_on_no_requests(
    tmp_path: Path,
) -> None:
    # Stopped before any request ended, as by the first-reply cap: measuring never started.
    loop_run = LoopRun(lanes=2, slice_turns=[8, 7], slice_turns_before_measuring=[1, 1])

    score = score_export(tmp_path / "profile_export.jsonl", loop_run)

    assert score.request_rows == 0
    assert score.pooled_speed.slice_requests.requests == 0
    assert score.window_throughput is None
    assert {check.status for check in score.checks} == {NOT_APPLICABLE}
    assert score.checks_slice_requests == []


def test_score_export_counts_output_in_the_bin_in_which_it_arrived(
    tmp_path: Path,
) -> None:
    # A reply sent for load, 900 tokens over 20 minutes with no chunk from 600 s to 901 s: a server that stood
    # still. The user's own first measured reply is back within a second.
    _, gaps = reply_through_a_stall()

    def exported(end_s: int, tokens: int, **fields: object) -> dict[str, object]:
        metadata = {"benchmark_phase": "profiling", "lane": 0, "request_start_ns": 0, "request_end_ns": end_s * S}  # fmt: skip
        metrics = {
            "time_to_first_token": {"value": 1000.0, "unit": "ms"},
            "request_latency": {"value": end_s * 1000.0, "unit": "ms"},
            "output_sequence_length": {"value": tokens, "unit": "tokens"},
        }
        return {"metadata": metadata | fields.pop("metadata", {}), "metrics": metrics | fields}  # fmt: skip

    lines = [
        exported(1, 1, metadata={"outside_slice": False}),
        exported(1200, 900, metadata={"outside_slice": True}, inter_chunk_latency=gaps),
    ]
    requests_file = tmp_path / "profile_export.jsonl"
    requests_file.write_bytes(b"".join(orjson.dumps(line) + b"\n" for line in lines))
    loop_run = LoopRun(
        lanes=1,
        window=MeasuringWindow(start_ns=0, end_ns=1200 * S, ended_by="time"),
    )

    score = score_export(requests_file, loop_run)

    collapse = {check.name: check for check in score.checks}["throughput_collapse"]
    assert status_and_value(collapse) == (WARN, 1)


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

    score = score_export(requests_file, loop_run=None)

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
        "burst_delivery",
        "reasoning_share",
        "tool_call_share",
        "failed_requests",
        "length_refusals",
        "cache_misses",
        "first_token_wait",
        "completion",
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


@pytest.mark.parametrize(
    ("stream_s", "at_once"),
    [
        param(0.0, True, id="one-chunk"),
        param(0.05, True, id="faster-than-a-model-writes"),
        param(0.2, False, id="2,500-tokens-a-second"),
    ],
)  # fmt: skip
def test_check_burst_delivery_counts_long_replies_that_arrive_at_once(
    stream_s: float, at_once: bool
) -> None:
    # 500 tokens between the first token and the last content chunk.
    replies = [reply(500, start_s=0, content_end_s=stream_s, end_s=10)]

    check = check_burst_delivery(replies, DEFAULT_LEVELS["burst_delivery"])

    assert status_and_value(check) == (FAIL if at_once else OK, approx(100.0 * at_once))


def test_check_burst_delivery_short_replies_are_left_out() -> None:
    # A short reply can arrive in one chunk without being held back.
    replies = [reply(255, start_s=0, content_end_s=0)]

    assert check_burst_delivery(replies, DEFAULT_LEVELS["burst_delivery"]).status == NOT_APPLICABLE  # fmt: skip


def test_check_burst_delivery_a_few_fast_replies_pass() -> None:
    replies = [reply(500, content_end_s=0)] + [reply(500, content_end_s=5) for _ in range(9)]  # fmt: skip

    check = check_burst_delivery(replies, DEFAULT_LEVELS["burst_delivery"])

    assert status_and_value(check) == (OK, approx(10.0))


REASONING_MODEL = CheckLevels(invalid_below=10)


@pytest.mark.parametrize(
    ("reasoning_tokens", "status"),
    [
        param(50.0, OK, id="half-the-output"),
        param(10.0, OK, id="at-the-floor"),
        param(9.0, FAIL, id="under-the-floor"),
        param(0.0, FAIL, id="reasoning-off"),
    ],
)  # fmt: skip
def test_check_reasoning_share_model_that_reasons_has_a_floor(
    reasoning_tokens: float, status: RunCheckStatus
) -> None:
    replies = [reply(100, reasoning_tokens=reasoning_tokens)]

    check = check_reasoning_share(replies, REASONING_MODEL)

    assert status_and_value(check) == (status, approx(reasoning_tokens))


def test_check_reasoning_share_count_on_a_few_replies_does_not_pass_the_floor() -> None:
    # Half the output is reasoning on the one reply that reports a count; the other nine report none.
    replies = [reply(100, reasoning_tokens=50.0)] + [
        reply(100, reasoning_tokens=None) for _ in range(9)
    ]

    check = check_reasoning_share(replies, REASONING_MODEL)

    assert status_and_value(check) == (FAIL, approx(5.0))
    assert "on 1 of 10 replies" in check.detail


def test_check_reasoning_share_model_with_no_floor_is_not_failed() -> None:
    replies = [reply(100, reasoning_tokens=0.0)]

    assert check_reasoning_share(replies, DEFAULT_LEVELS["reasoning_share"]).status == OK  # fmt: skip


def test_check_reasoning_share_server_that_reports_no_count_is_not_reported() -> None:
    # Otherwise a server would escape the floor by leaving the count out.
    replies = [reply(100, reasoning_tokens=None)]

    assert check_reasoning_share(replies, REASONING_MODEL).status == NOT_REPORTED


def test_check_reasoning_share_model_with_no_floor_and_no_count_is_not_applicable() -> (
    None
):
    replies = [reply(100, reasoning_tokens=None)]

    check = check_reasoning_share(replies, DEFAULT_LEVELS["reasoning_share"])

    assert check.status == NOT_APPLICABLE


def lane_reply(lane: int, *, end_s: float = 10.0, measured: bool = True) -> RequestRow:
    return RequestRow(
        lane=lane,
        measured=measured,
        start_ns=0,
        end_ns=round(end_s * S),
        first_token_ns=0,
        output_tokens=10.0,
        failed=False,
    )


def test_check_completion_in_slices_user_with_two_turns_and_no_measured_reply_fails() -> (
    None
):
    window = MeasuringWindow(start_ns=0, end_ns=100 * S, ended_by="slices")
    # Lane 1's slice holds one turn, which goes out before measuring: nothing is owed.
    loop_run = LoopRun(
        lanes=3,
        window=window,
        slice_turns=[5, 1, 4],
        slice_turns_before_measuring=[1, 1, 1],
    )
    replies = [lane_reply(0)]

    check = check_completion_in_slices(replies, loop_run, DEFAULT_LEVELS["completion"])

    assert status_and_value(check) == (FAIL, 1)
    assert "1 of 2 users" in check.detail and "user 2" in check.detail


def test_check_completion_in_slices_user_whose_first_request_was_sent_again_is_owed_nothing() -> (
    None
):
    window = MeasuringWindow(start_ns=0, end_ns=100 * S, ended_by="slices")
    # Lane 1's first request failed, so its second and last slice turn also went out before measuring.
    loop_run = LoopRun(
        lanes=2,
        window=window,
        slice_turns=[5, 2],
        slice_turns_before_measuring=[1, 2],
    )

    check = check_completion_in_slices(
        [lane_reply(0)], loop_run, DEFAULT_LEVELS["completion"]
    )

    assert status_and_value(check) == (OK, 0)
    assert "1 of 1 users" in check.detail


def test_check_completion_in_slices_no_user_with_a_turn_to_measure_is_not_applicable() -> (
    None
):
    window = MeasuringWindow(start_ns=0, end_ns=100 * S, ended_by="slices")
    loop_run = LoopRun(
        lanes=2,
        window=window,
        slice_turns=[1, 1],
        slice_turns_before_measuring=[1, 1],
    )

    check = check_completion_in_slices([], loop_run, DEFAULT_LEVELS["completion"])

    assert check.status == NOT_APPLICABLE


def test_check_completion_in_slices_every_user_owed_one_has_one_passes() -> None:
    window = MeasuringWindow(start_ns=0, end_ns=100 * S, ended_by="slices")
    loop_run = LoopRun(
        lanes=3,
        window=window,
        slice_turns=[5, 1, 4],
        slice_turns_before_measuring=[1, 1, 1],
    )

    check = check_completion_in_slices(
        [lane_reply(0), lane_reply(2)], loop_run, DEFAULT_LEVELS["completion"]
    )

    assert status_and_value(check) == (OK, 0)


@pytest.mark.parametrize(
    "loop_run",
    [
        param(None, id="no-loop-run"),
        param(LoopRun(lanes=2, slice_turns=[3, 3], slice_turns_before_measuring=[1, 1]), id="never-measured"),
        param(LoopRun(lanes=2, window=MeasuringWindow(start_ns=0, end_ns=S, ended_by="time")), id="export-with-no-slices"),
    ],
)  # fmt: skip
def test_check_completion_in_slices_run_it_cannot_judge_is_not_applicable(
    loop_run: LoopRun | None,
) -> None:
    check = check_completion_in_slices([], loop_run, DEFAULT_LEVELS["completion"])

    assert check.status == NOT_APPLICABLE


def test_check_completion_in_window_every_user_must_complete_a_request_in_flight_inside_it() -> (
    None
):
    window = MeasuringWindow(start_ns=5 * S, end_ns=100 * S, ended_by="time")
    loop_run = LoopRun(lanes=4, window=window)
    rows = [
        lane_reply(0, end_s=50),
        # Past its slice, but a completed request all the same.
        lane_reply(1, end_s=60, measured=False),
        # Still coming when measuring stopped, and left to finish.
        lane_reply(2, end_s=130),
        # Over before measuring started.
        lane_reply(3, end_s=4),
    ]

    check = check_completion_in_window(rows, loop_run, DEFAULT_LEVELS["completion"])

    assert status_and_value(check) == (FAIL, 1)
    assert "3 of 4 users" in check.detail and "user 3" in check.detail


def test_check_prompt_vs_recorded_server_that_reports_no_prompt_count_is_not_reported() -> (
    None
):
    replies = [reply(prompt_tokens=None, recorded_input=1000)]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert check.status == NOT_REPORTED
    assert "reported no prompt token count" in check.detail


def test_check_prompt_vs_recorded_dataset_with_no_recorded_sizes_is_not_applicable() -> (
    None
):
    replies = [reply(prompt_tokens=1000, recorded_input=None)]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert check.status == NOT_APPLICABLE


def no_usage_reply() -> RequestRow:
    """A request that succeeded on a server that reports no token usage."""
    return RequestRow(
        lane=0,
        measured=True,
        start_ns=0,
        end_ns=10 * S,
        first_token_ns=S,
        output_tokens=0.0,
        failed=False,
        replied=False,
    )


TOOL_CALL_FLOOR = CheckLevels(flag_below=90, invalid_below=50)


def replies_ending_in(tool_calls: int, stop: int) -> list[RequestRow]:
    return [reply(finish_reason="tool_calls") for _ in range(tool_calls)] + [
        reply(finish_reason="stop") for _ in range(stop)
    ]


def test_check_tool_call_share_healthy_server_ends_most_replies_in_a_tool_call() -> (
    None
):
    check = check_tool_call_share(replies_ending_in(97, 3), TOOL_CALL_FLOOR)

    assert status_and_value(check) == (OK, approx(97))


def test_check_tool_call_share_server_with_no_tool_parser_fails() -> None:
    """Such a server returns the calls as text: every reply ends as an ordinary answer."""
    check = check_tool_call_share(replies_ending_in(0, 100), TOOL_CALL_FLOOR)

    assert status_and_value(check) == (FAIL, 0)
    assert "0 of 100 replies ended in a tool call" in check.detail


def test_check_tool_call_share_server_that_loses_some_calls_is_flagged() -> None:
    check = check_tool_call_share(replies_ending_in(80, 20), TOOL_CALL_FLOOR)

    assert status_and_value(check) == (WARN, approx(80))


def test_check_tool_call_share_reply_with_no_finish_reason_counts_as_no_tool_call() -> (
    None
):
    """A finish reason on a few replies must not pass the floor for all of them."""
    replies = replies_ending_in(10, 0) + [reply(finish_reason=None) for _ in range(90)]

    check = check_tool_call_share(replies, TOOL_CALL_FLOOR)

    assert status_and_value(check) == (FAIL, approx(10))


def test_check_tool_call_share_no_finish_reason_at_all_is_not_reported_where_there_is_a_floor() -> (
    None
):
    replies = [reply(finish_reason=None) for _ in range(5)]

    with_floor = check_tool_call_share(replies, TOOL_CALL_FLOOR)
    without = check_tool_call_share(replies, CheckLevels())

    assert (with_floor.status, without.status) == (NOT_REPORTED, NOT_APPLICABLE)


def test_check_tool_call_share_dataset_with_no_floor_is_not_graded() -> None:
    """A dataset of your own may call no tools: only a settings file that states a floor grades this."""
    check = check_tool_call_share(replies_ending_in(0, 100), CheckLevels())

    assert check.status == OK


def test_reply_checks_server_that_reports_no_usage_gets_every_check_not_reported() -> (
    None
):
    # Every one of these checks reads token counts: with none, a plain 'no replies' would let the run through.
    checks = {
        check.name: check
        for check in reply_checks(
            [no_usage_reply()], DEFAULT_LEVELS, "measured replies"
        )
    }
    # The usage checks with no level for this model could not have flagged the run anyway.
    reasoning = checks.pop("reasoning_share")
    after_content = checks.pop("time_after_last_content")
    # The tool-call check reads finish reasons, which this server gave: it does not need the token counts.
    tool_calls = checks.pop("tool_call_share")

    assert {check.status for check in checks.values()} == {NOT_REPORTED}
    assert reasoning.status == NOT_APPLICABLE
    assert after_content.status == NOT_APPLICABLE
    assert "token usage" not in tool_calls.detail
    assert "0 of 1 replies ended in a tool call" in tool_calls.detail
    assert "reported no token usage on the 1 measured replies" in checks["replies_at_cap"].detail  # fmt: skip


def test_request_checks_server_that_reports_no_usage_gets_the_throughput_bins_not_reported() -> (
    None
):
    window = MeasuringWindow(start_ns=0, end_ns=3600 * S, ended_by="time")
    loop_run = LoopRun(lanes=1, window=window)

    checks = {
        check.name: check
        for check in request_checks(
            [no_usage_reply()], loop_run, DEFAULT_LEVELS, waits=None
        )
    }

    # With no token counts every bin reads zero, which is not a healthy run.
    assert checks["throughput_collapse"].status == NOT_REPORTED
    assert checks["failed_requests"].status == FAIL


def test_reply_checks_run_with_no_successful_request_is_not_applicable() -> None:
    checks = reply_checks([], DEFAULT_LEVELS, "measured replies")

    assert {check.status for check in checks} == {NOT_APPLICABLE}


def test_reply_checks_field_the_models_settings_require_fails_when_not_reported() -> (
    None
):
    required = CheckLevels(flag_above=0.3, invalid_above=1, field_required=True)
    levels = {**DEFAULT_LEVELS, "replies_at_cap": required}

    checks = {
        check.name: check
        for check in reply_checks([no_usage_reply()], levels, "measured replies")
    }

    assert checks["replies_at_cap"].status == FAIL
    assert checks["looping_replies"].status == NOT_REPORTED


def test_levels_for_models_stated_levels_replace_the_shipped_ones() -> None:
    stated = CheckLevels(flag_above=0.05, invalid_above=0.25, min_count=3)
    settings = ModelSettings(model="kimi", sampling=NEUTRAL_SAMPLING, checks={"replies_at_cap": stated})  # fmt: skip

    levels = levels_for(settings)

    assert levels["replies_at_cap"] == stated
    assert levels["failed_requests"] == DEFAULT_LEVELS["failed_requests"]


def test_levels_for_model_with_no_settings_gets_the_shipped_levels() -> None:
    assert levels_for(None) == DEFAULT_LEVELS


def test_levels_for_check_that_does_not_exist_is_refused() -> None:
    settings = ModelSettings(model="kimi", sampling=NEUTRAL_SAMPLING, checks={"reply_at_cap": CheckLevels()})  # fmt: skip

    with pytest.raises(ValueError, match="reply_at_cap"):
        levels_for(settings)


def test_check_rows_sound_request_that_appears_twice_fails_request_records() -> None:
    once = reply(100)
    rows = [
        replace(once, request_id="a"),
        replace(once, request_id="a"),
        replace(once, request_id="b"),
    ]

    unsound = check_rows_sound(rows, every_row_names_its_lane=True)

    assert unsound.status == RunCheckStatus.FAIL
    assert "1 rows repeat a request that has another row" in unsound.detail


def test_check_rows_sound_row_with_no_user_fails_request_records_for_a_client_that_names_it() -> (
    None
):
    rows = [reply(100), replace(reply(100), lane=None)]

    unsound = check_rows_sound(rows, every_row_names_its_lane=True)

    assert "1 rows do not name the user that sent them" in unsound.detail
    # An export from before every row named its lane is not at fault.
    assert check_rows_sound(rows, every_row_names_its_lane=False) is None


def test_check_rows_sound_whole_file_has_no_fault() -> None:
    assert (
        check_rows_sound([reply(100), reply(50)], every_row_names_its_lane=True) is None
    )


def test_request_checks_low_throughput_bin_stands_when_no_measured_reply_has_a_token_count() -> (
    None
):
    # The bins count requests sent for load too. With no measured reply the first three are left out; the third
    # of the other four carries a tenth of the others' tokens.
    sent_for_load = output_per_bin([3000, 3000, 3000, 3000, 3000, 300, 3000])
    loop_run = LoopRun(
        lanes=1,
        window=MeasuringWindow(start_ns=0, end_ns=2100 * S, ended_by="time"),
    )

    checks = {
        check.name: check
        for check in request_checks(
            [*sent_for_load, no_usage_reply()], loop_run, DEFAULT_LEVELS, waits=None
        )
    }

    assert status_and_value(checks["throughput_collapse"]) == (WARN, 1)


def test_check_looping_replies_unchecked_reply_and_missing_finish_reasons_say_both() -> (
    None
):
    replies = [
        reply(64, max_tokens=64, compression_pct=None, finish_reason=None),
        reply(10, max_tokens=64, finish_reason=None),
    ]

    check = check_looping_replies(replies, DEFAULT_LEVELS["looping_replies"])

    assert status_and_value(check) == (NOT_REPORTED, approx(0))
    assert "carry no compression figure" in check.detail
    assert "carried no finish reason" in check.detail


def test_check_output_in_capped_replies_finish_reason_on_only_some_replies_is_not_reported() -> (
    None
):
    replies = [reply(10, max_tokens=64), reply(10, max_tokens=64, finish_reason=None)]

    check = check_output_in_capped_replies(
        replies, DEFAULT_LEVELS["output_in_capped_replies"]
    )

    assert status_and_value(check) == (NOT_REPORTED, approx(0))


def test_check_failed_requests_many_replies_with_no_token_count_still_fail() -> None:
    requests = [reply() for _ in range(97)] + [no_usage_reply() for _ in range(3)]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (FAIL, approx(3.0))


def test_check_replies_at_cap_check_with_no_level_is_not_flagged_for_a_missing_finish_reason() -> (
    None
):
    # A model's settings can leave a check with no level: it then flags nothing.
    replies = [reply(10, max_tokens=64, finish_reason=None) for _ in range(5)]

    check = check_replies_at_cap(replies, CheckLevels())

    assert check.status == OK
