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
    CHECK_THAT_READS,
    DEFAULT_LEVELS,
    check_completion_in_slices,
    check_completion_in_window,
    check_failed_requests,
    check_first_token_wait,
    check_output_vs_recorded,
    check_prompt_vs_recorded,
    check_replies_at_cap,
    check_rows_sound,
    check_time_after_last_content,
    levels_for,
    records_missing_check,
    reply_checks,
    request_checks,
    score_export,
    slice_checks,
    without_requiring,
)
from aiperf.metrics.loop_scoring import (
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
OK, FAIL = RunCheckStatus.OK, RunCheckStatus.FAIL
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
        param(80.0, OK, id="twenty-percent-under-is-ok"),
        param(79.0, FAIL, id="over-twenty-percent-under-is-invalid"),
        param(130.0, OK, id="thirty-percent-over-is-ok"),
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

    assert status_and_value(check) == (FAIL, approx(0.6))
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


def test_check_replies_at_cap_failure_stands_when_no_finish_reason_is_reported() -> (
    None
):
    replies = [reply(64, max_tokens=64, finish_reason=None) for _ in range(5)]

    assert check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"]).status == FAIL  # fmt: skip


def test_check_replies_at_cap_grades_against_the_models_own_levels() -> None:
    replies = [reply(64, max_tokens=64) for _ in range(3)] + [
        reply(10, max_tokens=64) for _ in range(997)
    ]
    stricter = CheckLevels(invalid_above=0.25, min_count=3)

    # 0.3% of replies.
    assert check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"]).status == OK
    assert check_replies_at_cap(replies, stricter).status == FAIL


@pytest.mark.parametrize(
    ("tokens", "status"),
    [
        param(16_384, FAIL, id="a-limit-of-the-servers-own"),
        param(32_700, OK, id="the-cap-as-the-server-counts-it"),
        param(32_768, OK, id="the-cap-we-sent"),
    ],
)  # fmt: skip
def test_check_replies_at_cap_one_reply_cut_below_its_cap_makes_the_run_invalid(
    tokens: int, status: RunCheckStatus
) -> None:
    replies = [reply(tokens, max_tokens=32_768, finish_reason="length")] + [
        reply(500, max_tokens=32_768) for _ in range(3_000)
    ]

    check = check_replies_at_cap(replies, DEFAULT_LEVELS["replies_at_cap"])

    assert status_and_value(check) == (status, approx(100 / 3_001))
    assert ("the server cut them" in check.detail) is (status == FAIL)
    assert check.limits == "fail > 0.5%, from 3 capped replies, fail when the server cuts any below its cap"  # fmt: skip


@pytest.mark.parametrize(
    ("content_end_s", "status"),
    [
        param(9.0, OK, id="ten-percent-is-ok"),
        param(8.9, FAIL, id="over-ten-percent-is-invalid"),
    ],
)  # fmt: skip
def test_check_time_after_last_content_grades_the_share_of_request_time(
    content_end_s: float, status: RunCheckStatus
) -> None:
    levels = CheckLevels(invalid_above=10)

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
        reply(prompt_tokens=1005, recorded_input=1000),
        # Left out: the turn has no recorded prompt size to compare with.
        reply(prompt_tokens=5000, recorded_input=None),
    ]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert status_and_value(check) == (OK, approx(0.5))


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


def test_check_failed_requests_few_failures_with_token_counts_on_every_reply_pass() -> (
    None
):
    requests = [reply() for _ in range(999)] + [reply(failed=True)]

    check = check_failed_requests(requests, DEFAULT_LEVELS["failed_requests"])

    assert status_and_value(check) == (OK, approx(0.1))


@pytest.mark.parametrize(
    ("longest_after_first_s", "status"),
    [
        param(600.0, OK, id="ten-minutes-is-ok"),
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
        over_5_minutes=1,
        over_invalid=1,
    )

    check = check_first_token_wait(waits, DEFAULT_LEVELS["first_token_wait"])

    assert "The request that waited got no first token" in check.detail


def ten_minute_wait(reply_tokens: float | None, reply_s: float | None) -> RunCheck:
    """The check on a run whose longest wait was 604.9 s, for a reply of the given tokens and time."""
    waits = FirstTokenWaits(
        longest_after_first_s=604.9,
        longest_after_first_reply_tokens=reply_tokens,
        longest_after_first_reply_s=reply_s,
        over_5_minutes=1,
        over_invalid=1,
    )
    return check_first_token_wait(waits, DEFAULT_LEVELS["first_token_wait"])


@pytest.mark.parametrize(
    ("reply_s", "took"), [(0.2, "200 ms"), (131.0, "131.0 s")], ids=["came-whole", "streamed"]
)  # fmt: skip
def test_check_first_token_wait_says_how_long_the_reply_after_the_longest_wait_took(
    reply_s: float, took: str
) -> None:
    check = ten_minute_wait(reply_tokens=6547, reply_s=reply_s)

    assert f"carried 6,547 output tokens and took {took} from its first token to its end." in check.detail  # fmt: skip
    assert status_and_value(check) == (FAIL, approx(604.9))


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


@pytest.mark.parametrize(
    ("sent_at_s", "says"),
    [
        param([100, 200], "All of them were sent before measuring started.", id="both-before"),
        param([100, 2000], " 1 of them was sent before measuring started.", id="one-of-two-before"),
        param([2000, 3000], None, id="both-while-measuring"),
    ],
)  # fmt: skip
def test_request_checks_long_waits_sent_before_measuring_are_counted_and_no_flag(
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
    assert status_and_value(check) == (OK, 400)
    assert ("before measuring started" in check.detail) is (says is not None)
    assert says is None or says in check.detail


MODELS = ("deepseek-v4.1-flash-1017", "ergo", "kimi-k3.1-pro")


def model_levels(model: str = "kimi-k3.1-pro") -> dict[str, CheckLevels]:
    return levels_for(load_model_settings(AGENTPERF_V2.model_settings_dir, model))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    ("left_out", "check_name"),
    [
        param("prompt_tokens", "prompt_vs_recorded", id="prompt-tokens"),
        param("finish_reason", "replies_at_cap", id="finish-reasons"),
    ],
)  # fmt: skip
def test_request_checks_field_the_server_leaves_out_fails_the_run_on_every_model(
    model: str, left_out: str, check_name: str
) -> None:
    whole = {"prompt_tokens": 10_000, "finish_reason": "tool_calls"}

    def status(fields: dict[str, object], levels: dict[str, CheckLevels]) -> RunCheckStatus:  # fmt: skip
        rows = [reply(recorded_input=10_000, **fields) for _ in range(10)]
        checks = request_checks(rows, None, levels, waits=None)
        return next(check.status for check in checks if check.name == check_name)

    levels = model_levels(model)
    assert status(whole, levels) == OK
    assert status(whole | {left_out: None}, levels) == FAIL
    assert status(whole | {left_out: None}, without_requiring(levels, CHECK_THAT_READS)) == NOT_REPORTED  # fmt: skip


def capped_replies(cut: int, reason: str | None, of: int = 10_000) -> list[RequestRow]:
    """Replies the server cut below the cap that was sent, and the rest, which ended in a tool call."""
    return [reply(10, max_tokens=64, finish_reason=reason if i < cut else "tool_calls") for i in range(of)]  # fmt: skip


def test_reply_checks_one_reply_without_a_finish_reason_flags_nothing() -> None:
    checks = reply_checks(capped_replies(1, None), model_levels(), "replies")

    assert next(c.status for c in checks if c.name == "replies_at_cap") == OK


@pytest.mark.parametrize("reason", ["length", None])
def test_check_replies_at_cap_leaving_out_the_reason_does_not_hide_the_replies_it_cut(
    reason: str | None,
) -> None:
    # 0.5% of replies, as many as may lack a reason. With one, they are seen to be cut. Without, they count as capped.
    levels = CheckLevels(invalid_above=0.4, min_count=3)
    check = check_replies_at_cap(capped_replies(50, reason), levels)

    assert status_and_value(check) == (FAIL, approx(0.5))


def test_reply_checks_over_half_a_percent_without_a_finish_reason_fails() -> None:
    checks = {c.name: c.status for c in reply_checks(capped_replies(51, None), model_levels(), "replies")}  # fmt: skip

    assert checks["replies_at_cap"] == FAIL


def test_request_checks_one_request_refused_as_too_long_makes_the_run_invalid() -> None:
    # Far under the 1% at which failed requests make a run invalid.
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
        "time_after_last_content",
        "prompt_vs_recorded",
        "failed_requests",
        "length_refusals",
        "first_token_wait",
        "fairness",
        "completion",
        "power_coverage",
    ]


@pytest.mark.parametrize(
    ("served", "status"),
    [
        param(1010, OK, id="one-percent-over-is-ok"),
        param(990, OK, id="one-percent-under-is-ok"),
        param(1011, FAIL, id="over-one-percent-over-is-invalid"),
        param(989, FAIL, id="over-one-percent-under-is-invalid"),
    ],
)  # fmt: skip
def test_check_prompt_vs_recorded_levels(served: int, status: RunCheckStatus) -> None:
    replies = [reply(prompt_tokens=served, recorded_input=1000)]

    check = check_prompt_vs_recorded(replies, DEFAULT_LEVELS["prompt_vs_recorded"])

    assert check.status == status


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
    # A check with no level could not have flagged the run anyway.
    after_content = checks.pop("time_after_last_content")

    assert {check.status for check in checks.values()} == {NOT_REPORTED}
    assert after_content.status == NOT_APPLICABLE
    assert "reported no token usage on the 1 measured replies" in checks["replies_at_cap"].detail  # fmt: skip


def test_reply_checks_run_with_no_successful_request_is_not_applicable() -> None:
    checks = reply_checks([], DEFAULT_LEVELS, "measured replies")

    assert {check.status for check in checks} == {NOT_APPLICABLE}


def test_reply_checks_field_the_models_settings_require_fails_when_not_reported() -> (
    None
):
    required = CheckLevels(invalid_above=1, field_required=True)
    levels = {**DEFAULT_LEVELS, "replies_at_cap": required}

    checks = {
        check.name: check
        for check in reply_checks([no_usage_reply()], levels, "measured replies")
    }

    assert checks["replies_at_cap"].status == FAIL
    assert checks["output_vs_recorded"].status == NOT_REPORTED


def test_levels_for_models_stated_levels_replace_the_shipped_ones() -> None:
    stated = CheckLevels(invalid_above=0.25, min_count=3)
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
