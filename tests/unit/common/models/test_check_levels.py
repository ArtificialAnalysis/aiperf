# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from pytest import param

from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.run_check_models import CheckLevels, RunCheck

TWO_SIDED = CheckLevels(invalid_below=-20, invalid_above=30)


@pytest.mark.parametrize(
    ("value", "status"),
    [
        param(0.0, RunCheckStatus.OK, id="inside"),
        param(30.0, RunCheckStatus.OK, id="at-the-level"),
        param(-20.1, RunCheckStatus.FAIL, id="under-the-low-level"),
        param(30.1, RunCheckStatus.FAIL, id="over-the-high-level"),
    ],
)  # fmt: skip
def test_status_grades_a_value_against_each_side(
    value: float, status: RunCheckStatus
) -> None:
    assert TWO_SIDED.status(value) == status


@pytest.mark.parametrize(
    ("levels", "unit", "words"),
    [
        param(TWO_SIDED, "%", "fail < -20% or > 30%", id="two-sided"),
        param(CheckLevels(invalid_above=0.5, min_count=3), "%", "fail > 0.5%, from 3 capped replies", id="with-a-minimum"),
        param(CheckLevels(invalid_below=90, field_required=True), "", "fail < 90, fail when not reported", id="with-a-required-field"),
        param(CheckLevels(), "%", "", id="reported-only"),
    ],
)  # fmt: skip
def test_in_words_names_the_levels_that_apply(
    levels: CheckLevels, unit: str, words: str
) -> None:
    assert levels.in_words(unit) == words


def test_levels_no_value_would_pass_are_refused() -> None:
    with pytest.raises(ValueError, match="is over invalid_above"):
        CheckLevels(invalid_below=5, invalid_above=1)


def test_run_check_reads_the_older_unavailable_status_as_not_applicable() -> None:
    # Results files from before the status was split carried no flag on it.
    check = RunCheck(name="replies_at_cap", status="UNAVAILABLE", limits="", detail="")

    assert check.status == RunCheckStatus.NOT_APPLICABLE


def test_grades_check_with_no_level_cannot_invalidate() -> None:
    assert not CheckLevels().grades
    assert CheckLevels(invalid_below=10).grades
    assert CheckLevels(field_required=True).grades
