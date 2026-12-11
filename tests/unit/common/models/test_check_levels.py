# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.run_check_models import CheckLevels, RunCheck

TWO_SIDED = CheckLevels(flag_below=-15, flag_above=15, invalid_below=-20, invalid_above=30)  # fmt: skip


@pytest.mark.parametrize(
    ("value", "status"),
    [
        param(0.0, RunCheckStatus.OK, id="inside"),
        param(15.0, RunCheckStatus.OK, id="at-the-flag-level"),
        param(15.1, RunCheckStatus.WARN, id="over-the-flag-level"),
        param(-15.1, RunCheckStatus.WARN, id="under-the-low-flag-level"),
        param(-20.1, RunCheckStatus.FAIL, id="under-the-low-invalid-level"),
        param(25.0, RunCheckStatus.WARN, id="the-high-side-is-looser"),
        param(30.1, RunCheckStatus.FAIL, id="over-the-invalid-level"),
    ],
)  # fmt: skip
def test_status_grades_a_value_against_each_side(
    value: float, status: RunCheckStatus
) -> None:
    assert TWO_SIDED.status(value) == status


def test_status_check_with_no_invalid_level_only_flags() -> None:
    assert CheckLevels(flag_above=1).status(1_000_000) == RunCheckStatus.WARN


@pytest.mark.parametrize(
    ("levels", "unit", "words"),
    [
        param(TWO_SIDED, "%", "warn < -15% or > 15%, fail < -20% or > 30%", id="two-sided"),
        param(CheckLevels(flag_above=0.5, invalid_above=1), "%", "warn > 0.5%, fail > 1%", id="one-sided"),
        param(CheckLevels(flag_above=300), " s", "warn > 300 s", id="flag-only"),
        param(CheckLevels(flag_above=0.05, invalid_above=0.25, min_count=3), "%", "warn > 0.05%, fail > 0.25%, from 3 capped replies", id="with-a-minimum"),
        param(CheckLevels(invalid_below=10, field_required=True), "%", "fail < 10%, fail when not reported", id="with-a-required-field"),
    ],
)  # fmt: skip
def test_in_words_names_the_levels_that_apply(
    levels: CheckLevels, unit: str, words: str
) -> None:
    assert levels.in_words(unit) == words


@pytest.mark.parametrize(
    "levels",
    [
        param({"flag_above": 2, "invalid_above": 1}, id="invalid-inside-flag"),
        param({"flag_below": 5, "flag_above": 1}, id="low-side-over-high-side"),
        param({"invalid_below": -1, "flag_below": -3}, id="invalid-inside-flag-on-the-low-side"),
    ],
)  # fmt: skip
def test_levels_out_of_order_are_refused(levels: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="out of order"):
        CheckLevels(**levels)


def test_run_check_reads_the_older_unavailable_status_as_not_applicable() -> None:
    # Results files from before the status was split carried no flag on it.
    check = RunCheck(name="replies_at_cap", status="UNAVAILABLE", limits="", detail="")

    assert check.status == RunCheckStatus.NOT_APPLICABLE


def test_grades_check_with_no_level_cannot_flag_or_invalidate() -> None:
    assert not CheckLevels().grades
    assert CheckLevels(invalid_below=10).grades
    assert CheckLevels(field_required=True).grades
