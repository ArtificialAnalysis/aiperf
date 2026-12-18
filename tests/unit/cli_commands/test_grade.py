# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.cli_commands.grade import app, grade
from aiperf.common.enums import RunCheckStatus
from aiperf.common.models.export_models import JsonExportData
from aiperf.common.models.loop_slice_times import LoopRun, MeasuringWindow
from aiperf.common.models.run_check_models import RunCheck
from aiperf.gpu_telemetry import amdsmi_collector

S = 1_000_000_000
REPLY = {
    "metadata": {
        "benchmark_phase": "profiling",
        "lane": 0,
        "outside_slice": False,
        "request_start_ns": 10 * S,
        "request_end_ns": 12 * S,
        "reply_end": {"max_tokens": 32_768, "finish_reason": "tool_calls"},
    },
    "metrics": {
        "time_to_first_token": {"value": 500.0, "unit": "ms"},
        "output_sequence_length": {"value": 100, "unit": "tokens"},
    },
}


def stored_check(name: str, status: RunCheckStatus) -> RunCheck:
    return RunCheck(name=name, status=status, limits="", detail="As the run left it.")


def write_run(
    directory: Path,
    checks: list[RunCheck] | None,
    reasons: list[str],
    rows: bytes,
    subset: str | None = "deepseek-v4.1-flash-1017/sets",
    **results_fields: Any,
) -> None:
    """A run's two exported files: its results, with the verdict it reached, and its per-request records. The run
    is of the published dataset's ``subset``, or of a file of the user's own when that is None."""
    results = JsonExportData(
        run_checks=checks,
        metadata={
            "scenario": "agentperf-v2",
            "submission_valid": not reasons,
            "submission_invalid_reasons": reasons,
        }
        | ({"dataset": {"hf_subset": subset}} if subset else {}),
        **results_fields,
    )
    (directory / "profile_export_aiperf.json").write_bytes(
        orjson.dumps(results.model_dump(mode="json", exclude_none=True))
    )
    (directory / "profile_export.jsonl").write_bytes(rows)


def graded(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return orjson.loads(capsys.readouterr().out)


def test_grade_healthy_run_is_a_valid_submission(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_valid"] is True
    assert verdict["pooled_speed"]["slice_requests"]["requests"] == 1


def test_grade_run_flagged_for_reporting_no_acceptance_length_loses_that_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checks = [stored_check("acceptance_length", RunCheckStatus.NOT_REPORTED)]
    write_run(tmp_path, checks, [], rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    statuses = {check["name"]: check["status"] for check in graded(capsys)["run_checks"]}  # fmt: skip
    assert statuses["acceptance_length"] == "not_applicable"


def test_grade_run_whose_server_metrics_were_unreachable_is_flagged_for_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # As candidates 14 and 15 stored it: no flag, and the reason in the detail alone.
    stored = stored_check("acceptance_length", RunCheckStatus.NOT_APPLICABLE)
    stored = stored.model_copy(update={"detail": "Server metrics at http://router:1/metrics were unreachable."})  # fmt: skip
    write_run(tmp_path, [stored], [], rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    statuses = {check["name"]: check["status"] for check in verdict["run_checks"]}
    assert statuses["acceptance_length"] == "not_reported"
    assert verdict["submission_valid"] is True


def write_run_with_power(directory: Path, checks: list[RunCheck]) -> None:
    """A run of two seconds on GPU-a, with an idle GPU-b on the same exporter."""
    window = MeasuringWindow(start_ns=10 * S, end_ns=12 * S, ended_by="slices")
    loop_run = LoopRun(lanes=1, window=window)
    write_run(directory, checks, [], rows=orjson.dumps(REPLY) + b"\n", loop_run=loop_run, request_rows=1)  # fmt: skip
    (directory / "gpu_telemetry_export.jsonl").write_bytes(
        b"\n".join(
            orjson.dumps(
                {
                    "timestamp_ns": 9 * S,
                    "gpu_index": index,
                    "gpu_uuid": uuid,
                    "gpu_model_name": "B300",
                    "telemetry_data": {"nvidia_power_usage": watts},
                }
            )
            for index, (uuid, watts) in enumerate([("GPU-a", 800), ("GPU-b", 200)])
        )
    )


def power_check(verdict: dict[str, Any]) -> dict[str, Any]:
    return next(c for c in verdict["run_checks"] if c["name"] == "power_coverage")


def test_grade_run_that_named_no_gpus_is_valid_once_they_are_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run_with_power(
        tmp_path, [stored_check("power_coverage", RunCheckStatus.FAIL)]
    )
    as_kimi_run(tmp_path, server_cannot_report=[])

    grade(tmp_path)
    unnamed = graded(capsys)
    (tmp_path / "gpus.txt").write_text("GPU-a\n")
    grade(tmp_path, serving_gpus=[str(tmp_path / "gpus.txt")])
    named = graded(capsys)

    assert "run_check_failed:power_coverage" in unnamed["submission_invalid_reasons"]
    assert unnamed["window_throughput"]["power"]["mean_power_w"] is None
    assert "run_check_failed:power_coverage" not in named["submission_invalid_reasons"]
    assert named["window_throughput"]["power"]["mean_power_w"] == 800
    assert power_check(named)["status"] == "ok"


@pytest.mark.parametrize(
    ("checks", "cannot_report"),
    [
        pytest.param([stored_check("power_coverage", RunCheckStatus.NOT_REPORTED)], ["power"], id="declared"),
        pytest.param([], [], id="from-before-power-was-checked"),
    ],
)  # fmt: skip
def test_grade_run_with_no_power_is_flagged_and_not_failed_when(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    checks: list[RunCheck],
    cannot_report: list[str],
) -> None:
    write_run_with_power(tmp_path, checks)
    (tmp_path / "gpu_telemetry_export.jsonl").unlink()
    as_kimi_run(tmp_path, server_cannot_report=cannot_report)

    grade(tmp_path)

    verdict = graded(capsys)
    assert power_check(verdict)["status"] == "not_reported"
    assert "run_check_failed:power_coverage" not in verdict["submission_invalid_reasons"]  # fmt: skip


def test_grade_takes_several_gpus_after_one_option() -> None:
    _, bound, _ = app.parse_args(["run", "--serving-gpus", "GPU-a", "GPU-b"])

    assert bound.arguments["serving_gpus"] == ["GPU-a", "GPU-b"]


def test_grade_with_a_gpu_list_that_is_not_there_says_so(tmp_path: Path) -> None:
    write_run(tmp_path, [], [], rows=orjson.dumps(REPLY) + b"\n")

    with pytest.raises(SystemExit, match="Could not use --serving-gpus: 'gpu.txt'"):
        grade(tmp_path, serving_gpus=["gpu.txt"])


def test_grade_with_a_power_file_it_cannot_use_still_grades_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    window = MeasuringWindow(start_ns=10 * S, end_ns=12 * S, ended_by="slices")
    loop_run = LoopRun(lanes=1, window=window)
    write_run(tmp_path, [], [], rows=orjson.dumps(REPLY) + b"\n", loop_run=loop_run)
    row = {
        "timestamp_ns": 9 * S,
        "gpu_index": -1,
        "gpu_uuid": "GPU-a",
        "gpu_model_name": "B300",
        "telemetry_data": {"nvidia_power_usage": 800},
    }
    (tmp_path / "gpu_telemetry_export.jsonl").write_bytes(orjson.dumps(row))

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_valid"] is True
    assert verdict["window_throughput"]["tokens_per_second"] > 0
    power = verdict["window_throughput"]["power"]
    assert power["tokens_per_second_per_megawatt"] is None
    assert "could not be worked out" in power["no_figure_because"]


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"gpu_telemetry": {"collector": "amdsmi"}}, id="a-library-this-machine-lacks"),
        pytest.param({"datasets": [{"system_prompt_file": "/not/on/this/machine.txt"}]}, id="a-file-this-machine-lacks"),
        pytest.param({"an_option_of_another_version": True}, id="another-version-of-aiperf"),
    ],
)  # fmt: skip
def test_grade_run_made_on_another_machine(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, Any],
) -> None:
    monkeypatch.setattr(amdsmi_collector, "amdsmi", None)
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["input_config"] = {
        "models": ["m"],
        "endpoint": {"urls": ["http://server:8000"]},
    } | settings
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    assert graded(capsys)["submission_valid"] is True


def as_kimi_run(directory: Path, **metadata: object) -> None:
    """Make the run in ``directory`` one of a model whose settings require a finish reason."""
    results_file = directory / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["metadata"] |= {"dataset": {"hf_subset": "kimi-k3.1-pro/sets"}} | metadata
    results_file.write_bytes(orjson.dumps(results))


@pytest.mark.parametrize(
    ("metadata", "status", "valid"),
    [
        pytest.param({"server_cannot_report": []}, "fail", False, id="nothing-declared"),
        pytest.param({"server_cannot_report": ["finish_reasons"]}, "not_reported", True, id="declared"),
        # Its own client may have failed to read the field, as one did: the server is not to blame for the file.
        pytest.param({}, "not_reported", True, id="from-before-a-missing-field-failed-a-run"),
    ],
)  # fmt: skip
def test_grade_run_without_finish_reasons(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    metadata: dict[str, object],
    status: str,
    valid: bool,
) -> None:
    row = orjson.loads(orjson.dumps(REPLY))
    del row["metadata"]["reply_end"]["finish_reason"]
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(row) + b"\n")
    as_kimi_run(tmp_path, **metadata)

    grade(tmp_path)

    verdict = graded(capsys)
    check = next(c for c in verdict["run_checks"] if c["name"] == "replies_at_cap")
    assert check["status"] == status
    assert ("Declared with --server-cannot-report" in check["detail"]) is bool(metadata.get("server_cannot_report"))  # fmt: skip
    assert verdict["submission_valid"] is valid
    assert verdict["server_cannot_report"] == metadata.get("server_cannot_report")


def test_grade_carries_over_what_the_per_request_file_cannot_give(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checks = [
        # Graded again from the file, where no request failed.
        stored_check("failed_requests", RunCheckStatus.FAIL),
        # Read from the server's metrics during the run.
        stored_check("acceptance_length", RunCheckStatus.WARN),
    ]
    reasons = ["run_check_failed:failed_requests", "run_stopped:dead_server"]
    write_run(tmp_path, checks, reasons, rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    statuses = {check["name"]: check["status"] for check in verdict["run_checks"]}
    assert statuses["failed_requests"] == "ok"
    assert statuses["acceptance_length"] == "warn"
    assert verdict["submission_invalid_reasons"] == ["run_stopped:dead_server"]
    assert verdict["submission_valid"] is False


def test_grade_file_the_run_found_short_of_records_stays_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The rows that survived a failed write look healthy on their own.
    checks = [stored_check("request_records", RunCheckStatus.FAIL)]
    reasons = ["run_check_failed:request_records"]
    write_run(tmp_path, checks, reasons, rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_invalid_reasons"] == ["run_check_failed:request_records"]
    assert verdict["submission_valid"] is False


def test_grade_per_request_file_that_cannot_be_read_exits_with_a_message(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, checks=[], reasons=[], rows=b"{not json\n")

    with pytest.raises(SystemExit, match="Could not read"):
        grade(tmp_path)


def test_grade_directory_with_no_run_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Not a run's artifact directory"):
        grade(tmp_path)


def test_grade_run_in_which_no_request_ended_is_graded_with_no_per_request_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No first reply came by the cap: the run wrote its stop, a count of no requests, and no per-request file.
    stop = {"reason": "first_reply_cap", "detail": "No first reply in 1,800 s."}
    reasons = ["run_stopped:first_reply_cap"]
    write_run(tmp_path, [], reasons, rows=b"", run_stop=stop, request_rows=0)
    (tmp_path / "profile_export.jsonl").unlink()

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_invalid_reasons"] == ["run_stopped:first_reply_cap"]
    assert {check["status"] for check in verdict["run_checks"]} == {"not_applicable"}
    assert verdict["pooled_speed"]["slice_requests"]["requests"] == 0


def test_grade_run_that_counted_requests_and_has_no_per_request_file_exits_with_a_message(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, checks=[], reasons=[], rows=b"", request_rows=3)
    (tmp_path / "profile_export.jsonl").unlink()

    with pytest.raises(SystemExit, match="missing: .*profile_export.jsonl"):
        grade(tmp_path)


def test_grade_uses_the_levels_of_the_runs_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["metadata"]["dataset"] = {"hf_subset": "kimi-k3.1-pro/sets"}
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    assert graded(capsys)["graded_with"] == {"model": "kimi-k3.1-pro", "levels": "model"}  # fmt: skip


def test_grade_older_results_file_gives_the_runs_model_in_its_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(
        tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n", subset=None
    )
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    # No dataset record in the metadata, as before it was written.
    results["input_config"] = {
        "models": ["served-model"],
        "endpoint": {"urls": ["http://localhost:8000/v1/chat/completions"]},
        "datasets": [
            {"name": "main", "type": "public", "dataset": "agentperf_v2", "hf_subset": "kimi-k3.1-pro/sets"}
        ],
        "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 16, "duration": 60}],
    }  # fmt: skip
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    assert graded(capsys)["graded_with"] == {"model": "kimi-k3.1-pro", "levels": "model"}  # fmt: skip


def test_grade_file_with_fewer_requests_than_the_run_wrote_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One healthy row is left of the three the run wrote: a copy cut short, or rows taken out.
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["request_rows"] = 3
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_valid"] is False
    assert verdict["submission_invalid_reasons"] == ["run_check_failed:request_records"]
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert "holds 1 profiling requests, and the run counted 3" in records[0]["detail"]


def test_grade_file_with_every_request_the_run_wrote_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["request_rows"] = 1
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    assert graded(capsys)["submission_valid"] is True


def test_grade_results_with_a_window_and_no_count_of_requests_are_flagged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A client new enough to export the run's window also exports its count: a file without one had it taken out.
    write_run(tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["loop_run"] = {"lanes": 1}
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    verdict = graded(capsys)
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert records[0]["status"] == "not_reported"
    assert verdict["submission_valid"] is True


def test_grade_file_that_holds_a_request_twice_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    twice = REPLY | {"metadata": REPLY["metadata"] | {"x_request_id": "request-1"}}
    write_run(tmp_path, checks=[], reasons=[], rows=(orjson.dumps(twice) + b"\n") * 2)

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_invalid_reasons"] == ["run_check_failed:request_records"]
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert "1 rows repeat a request that has another row" in records[0]["detail"]


def test_grade_check_the_saved_file_cannot_support_stays_as_the_run_graded_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The rows hold no recorded lengths to compare the replies with.
    checks = [stored_check("output_vs_recorded", RunCheckStatus.FAIL)]
    reasons = ["run_check_failed:output_vs_recorded"]
    write_run(tmp_path, checks, reasons, rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    kept = next(c for c in verdict["run_checks"] if c["name"] == "output_vs_recorded")
    assert kept["status"] == "fail"
    assert "Kept as the run graded it" in kept["detail"]
    assert reasons == verdict["submission_invalid_reasons"]


def test_grade_stored_check_that_this_aiperf_does_not_have_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run is graded by the rules of the aiperf that grades it."""
    checks = [stored_check("no_such_check", RunCheckStatus.FAIL)]
    reasons = ["run_check_failed:no_such_check"]
    write_run(tmp_path, checks, reasons, rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    assert "no_such_check" not in {check["name"] for check in verdict["run_checks"]}
    assert verdict["submission_valid"] is True


def test_grade_stop_is_read_from_the_results_not_only_from_the_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The reasons list has lost the stop that the results still record.
    write_run(
        tmp_path,
        checks=[],
        reasons=[],
        rows=orjson.dumps(REPLY) + b"\n",
        run_stop={"reason": "dead_server", "detail": "The server stopped answering."},
    )

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_invalid_reasons"] == ["run_stopped:dead_server"]
    assert verdict["submission_valid"] is False


def test_grade_run_that_changed_a_setting_that_shapes_it_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Made by an aiperf that only listed the setting as changed.
    results = JsonExportData(
        run_checks=[],
        metadata={
            "scenario": "agentperf-v2",
            "submission_valid": True,
            "submission_invalid_reasons": [],
            "dataset": {"hf_subset": "deepseek-v4.1-flash-1017/sets"},
            "changed_settings": {
                "AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS": {"value": 5400.0, "default": 1800},
                "AIPERF_HTTP_TCP_USER_TIMEOUT": {"value": 900000, "default": 30000},
            },
        },
    )  # fmt: skip
    (tmp_path / "profile_export_aiperf.json").write_bytes(
        orjson.dumps(results.model_dump(mode="json", exclude_none=True))
    )
    (tmp_path / "profile_export.jsonl").write_bytes(orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_invalid_reasons"] == ["changed_setting:AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS"]  # fmt: skip
    assert verdict["submission_valid"] is False


def test_grade_run_of_a_scenario_with_no_checks_gets_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every reply reaches its cap by design in such a scenario; that is not a failure there.
    write_run(tmp_path, checks=None, reasons=[], rows=orjson.dumps(REPLY) + b"\n")

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["run_checks"] is None
    assert verdict["submission_valid"] is True


def test_grade_run_from_a_file_of_the_users_own_names_no_model_and_is_not_valid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(
        tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n", subset=None
    )

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["graded_with"] == {"model": None, "levels": "default"}
    assert verdict["submission_invalid_reasons"] == ["model_settings_missing"]


def test_grade_model_option_grades_such_a_run_with_that_models_levels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(
        tmp_path, checks=[], reasons=[], rows=orjson.dumps(REPLY) + b"\n", subset=None
    )

    grade(tmp_path, model="kimi-k3.1-pro")

    verdict = graded(capsys)
    assert verdict["graded_with"] == {"model": "kimi-k3.1-pro", "levels": "model"}
    assert verdict["submission_valid"] is True


def test_grade_results_file_with_no_metadata_is_graded_without_a_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_run(tmp_path, checks=None, reasons=[], rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    del results["metadata"]
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    verdict = graded(capsys)
    assert verdict["submission_valid"] is None
    assert verdict["pooled_speed"]["slice_requests"]["requests"] == 1


def test_grade_failure_the_run_stored_is_not_replaced_by_a_missing_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A write failed during the run: it stored the failure, and no count. The rows that reached the file look sound.
    checks = [stored_check("request_records", RunCheckStatus.FAIL)]
    reasons = ["run_check_failed:request_records"]
    write_run(tmp_path, checks, reasons, rows=orjson.dumps(REPLY) + b"\n")
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["loop_run"] = {"lanes": 1}
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    verdict = graded(capsys)
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert [check["status"] for check in records] == ["fail"]
    assert verdict["submission_invalid_reasons"] == ["run_check_failed:request_records"]
    assert verdict["submission_valid"] is False


def test_grade_fault_in_the_rows_is_not_replaced_by_a_missing_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The count was taken out of the results, and a request has two rows.
    twice = REPLY | {"metadata": REPLY["metadata"] | {"x_request_id": "request-1"}}
    write_run(tmp_path, checks=[], reasons=[], rows=(orjson.dumps(twice) + b"\n") * 2)
    results_file = tmp_path / "profile_export_aiperf.json"
    results = orjson.loads(results_file.read_bytes())
    results["loop_run"] = {"lanes": 1}
    results_file.write_bytes(orjson.dumps(results))

    grade(tmp_path)

    verdict = graded(capsys)
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert [check["status"] for check in records] == ["fail"]
    assert verdict["submission_valid"] is False


def test_grade_failure_the_run_stored_and_one_found_in_the_rows_are_one_check_with_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    twice = REPLY | {"metadata": REPLY["metadata"] | {"x_request_id": "request-1"}}
    checks = [stored_check("request_records", RunCheckStatus.FAIL)]
    reasons = ["run_check_failed:request_records"]
    write_run(tmp_path, checks, reasons, rows=(orjson.dumps(twice) + b"\n") * 2)

    grade(tmp_path)

    verdict = graded(capsys)
    records = [c for c in verdict["run_checks"] if c["name"] == "request_records"]
    assert [check["status"] for check in records] == ["fail"]
    assert "1 rows repeat a request" in records[0]["detail"]
    assert "As the run left it." in records[0]["detail"]
    assert verdict["submission_invalid_reasons"] == ["run_check_failed:request_records"]
