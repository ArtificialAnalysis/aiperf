# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the resolved final config and its canonical hash."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest
import yaml
from pytest import param

from aiperf.common import environment as environment_module
from aiperf.common.scenario import ScenarioLockError
from aiperf.common.scenario.base import SCENARIO_RULES_VIOLATED_REASON
from aiperf.config import final_config as final_config_module
from aiperf.config.final_config import (
    CANON_VERSION,
    FINAL_CONFIG_FILENAME,
    FREE_ENVIRONMENT_SETTINGS,
    FREE_FIELD_SENTINEL,
    build_final_config,
    canonical_sha256,
    package_files_sha256,
    part_sha256,
    resolve_run_offline,
)
from aiperf.config.flags import CLIConfig
from aiperf.config.loader import validate_config_file
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.config.resolution.resolvers import build_default_resolver_chain
from aiperf.exporters.metrics_json_exporter import _final_config_metadata

SUBMISSION_CONFIG: dict[str, Any] = {
    "schemaVersion": "2.0",
    "randomSeed": 42,
    "benchmark": {
        "scenario": "agentperf-v2",
        "model": "served-model-name",
        "endpoint": {
            "url": "http://localhost:8000",
            "type": "chat",
            "streaming": True,
            "timeout": 3600,
            "extra": {"temperature": 1.0, "top_p": 1.0},
        },
        "dataset": {
            "type": "public",
            "dataset": "agentperf_v2",
            "hfSubset": "deepseek-v4.1-flash/public",
        },
        "tokenizer": {"name": "builtin"},
        "profiling": {
            "type": "concurrency",
            "concurrency": 1,
            "duration": 43200,
        },
    },
}

SUBMISSION_CONFIG_EXAMPLES = sorted(
    (Path(__file__).parents[3] / "docs").rglob("*.submission.yaml")
)

Edit = Callable[[dict[str, Any]], None]


def _write_config(tmp_path: Path, edit: Edit | None = None) -> Path:
    config = copy.deepcopy(SUBMISSION_CONFIG)
    if edit is not None:
        edit(config["benchmark"])
    path = tmp_path / "submission.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _offline_hash(config_path: Path, **flags: Any) -> str:
    assert set(flags) <= set(CLIConfig.model_fields), "unknown CLIConfig field"
    run = resolve_run_offline(CLIConfig(config_file=config_path, **flags))
    return canonical_sha256(build_final_config(run))


def _hash_with_env(
    monkeypatch: pytest.MonkeyPatch, config_path: Path, env: dict[str, str]
) -> str:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        final_config_module, "Environment", environment_module._Environment()
    )
    return _offline_hash(config_path)


def _set(*keys: str, value: Any) -> Edit:
    def edit(benchmark: dict[str, Any]) -> None:
        node = benchmark
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value

    return edit


@pytest.fixture
def submission_config(tmp_path: Path) -> Path:
    return _write_config(tmp_path)


@pytest.fixture
def reference_hash(submission_config: Path) -> str:
    return _offline_hash(submission_config)


@pytest.mark.parametrize(
    "extra",
    [
        param({"temperature": 1, "top_p": 1}, id="int"),
        param({"temperature": 1.0, "top_p": 1.0}, id="float"),
    ],
)  # fmt: skip
def test_canonical_sha256_integral_float_and_int_hash_the_same(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    reference = _offline_hash(
        _write_config(
            tmp_path,
            _set("endpoint", "extra", value={"temperature": 1.0, "top_p": 1.0}),
        )
    )
    assert (
        _offline_hash(_write_config(tmp_path, _set("endpoint", "extra", value=extra)))
        == reference
    )
    changed = _offline_hash(
        _write_config(
            tmp_path, _set("endpoint", "extra", value={**extra, "temperature": 0.5})
        )
    )
    assert changed != reference


def test_canonical_sha256_repeated_resolution_is_stable(
    submission_config: Path, reference_hash: str
) -> None:
    assert _offline_hash(submission_config) == reference_hash
    assert _offline_hash(submission_config) == reference_hash


def test_canonical_sha256_free_fields_do_not_change_hash(
    submission_config: Path, reference_hash: str
) -> None:
    assert (
        _offline_hash(
            submission_config,
            urls=["http://10.0.0.1:30000/v1"],
            model_names=["my-served-model"],
            concurrency=256,
        )
        == reference_hash
    )


@pytest.mark.parametrize(
    "flags",
    [
        param({"profile_export_prefix": Path("mine")}, id="export_prefix"),
        param({"export_level": "raw"}, id="export_level"),
        param({"slice_duration": 60.0}, id="slice_duration"),
        param({"no_gpu_telemetry": True}, id="no_gpu_telemetry"),
        param({"no_server_metrics": True}, id="no_server_metrics"),
        param({"mlflow_tracking_uri": "http://mlflow:5000"}, id="mlflow"),
        param({"stats_interval": 2.0}, id="stats_interval"),
        param({"zmq_ipc_path": Path("/tmp/aiperf-ipc")}, id="zmq_ipc_path"),
    ],
)  # fmt: skip
def test_canonical_sha256_export_and_plumbing_flags_do_not_change_hash(
    submission_config: Path, reference_hash: str, flags: dict[str, Any]
) -> None:
    assert _offline_hash(submission_config, **flags) == reference_hash


@pytest.mark.parametrize(
    "flags",
    [
        param({"extra_inputs": {"temperature": 0.0}}, id="extra_inputs_temperature"),
        param({"extra_inputs": {"seed": 7}}, id="extra_inputs_seed"),
        param({"endpoint_type": "completions"}, id="endpoint_type"),
        param({"timeout_seconds": 60.0}, id="request_timeout"),
        param({"trace_idle_gap_cap_seconds": 30.0}, id="trace_idle_gap_cap"),
        param({"system_idle_gap_cap_seconds": 30.0}, id="system_idle_gap_cap"),
        param({"inter_turn_delay_cap_seconds": 30.0}, id="inter_turn_delay_cap"),
        param({"tokenizer_revision": "0123abc"}, id="tokenizer_revision"),
        param({"benchmark_duration": 600.0}, id="benchmark_duration"),
    ],
)  # fmt: skip
def test_canonical_sha256_cli_flag_changes_hash(
    submission_config: Path, reference_hash: str, flags: dict[str, Any]
) -> None:
    assert _offline_hash(submission_config, **flags) != reference_hash


@pytest.mark.parametrize(
    "edit",
    [
        param(_set("dataset", "revision", value="0123abc"), id="dataset_revision"),
        param(_set("dataset", "sha256", value="ab" * 32), id="dataset_sha256"),
        param(_set("dataset", "hfSubset", value="kimi-k3/public"), id="dataset_subset"),
        param(_set("tokenizer", "revision", value="0123abc"), id="tokenizer_revision"),
        param(_set("scenario", value=None), id="scenario_name"),
        param(_set("endpoint", "headers", value={"x-route": "a"}), id="plain_header"),
        param(_set("endpoint", "headers", value={"x-max-tokens": "256"}), id="token_named_header"),
        param(_set("endpoint", "headers", value={"x-dynamo-session-id": "s"}), id="session_named_header"),
    ],
)  # fmt: skip
def test_canonical_sha256_config_edit_changes_hash(
    tmp_path: Path, reference_hash: str, edit: Edit
) -> None:
    assert _offline_hash(_write_config(tmp_path, edit)) != reference_hash


@pytest.mark.parametrize(
    "edit",
    [
        param(_set("endpoint", "apiKey", value="sk-secret"), id="api_key"),
        param(
            _set("endpoint", "headers", value={"Authorization": "Bearer secret"}),
            id="auth_header",
        ),
        param(_set("artifacts", "dir", value="/elsewhere/out"), id="artifact_dir"),
    ],
)  # fmt: skip
def test_canonical_sha256_credentials_and_artifact_dir_do_not_change_hash(
    tmp_path: Path, reference_hash: str, edit: Edit
) -> None:
    assert _offline_hash(_write_config(tmp_path, edit)) == reference_hash


@pytest.mark.parametrize(
    "env_var, value",
    [
        param("AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS", '["error"]', id="overflow_substrings"),
        param("AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT", "0.5", id="overflow_rate_limit"),
        param("AIPERF_AGENTX_ERROR_RATE_LIMIT", "0.5", id="error_rate_limit"),
        param("AIPERF_AGENTX_UNFINISHED_SLICES_LIMIT", "3", id="unfinished_slices_limit"),
        param("AIPERF_HTTP_CONNECTION_LIMIT", "16", id="connection_limit"),
        param("AIPERF_HTTP_FORCE_CLOSE", "true", id="force_close"),
        param("AIPERF_HTTP_KEEPALIVE_TIMEOUT", "1", id="keepalive_timeout"),
        param("AIPERF_HTTP_USE_DNS_CACHE", "false", id="use_dns_cache"),
        param("AIPERF_HTTP_TTL_DNS_CACHE", "1", id="ttl_dns_cache"),
        param("AIPERF_DATASET_PREFORMAT_PAYLOADS", "true", id="preformat_payloads"),
        param("AIPERF_DATASET_MMAP_PREFAULT", "false", id="mmap_prefault"),
        param("AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD", "50", id="metrics_threshold"),
        param("AIPERF_TIMING_MAX_CATCHUP_SECONDS", "5", id="timing"),
        param("AIPERF_SERVICE_DISABLE_UVLOOP", "true", id="uvloop"),
    ],
)  # fmt: skip
def test_canonical_sha256_behavior_env_var_changes_hash(
    monkeypatch: pytest.MonkeyPatch, submission_config: Path, env_var: str, value: str
) -> None:
    default_hash = _hash_with_env(monkeypatch, submission_config, {})
    changed_hash = _hash_with_env(monkeypatch, submission_config, {env_var: value})
    assert changed_hash != default_hash


@pytest.mark.parametrize(
    "env_var, value",
    [
        param("AIPERF_ZMQ_RCVTIMEO", "1234", id="zmq"),
        param("AIPERF_UI_REALTIME_METRICS_ENABLED", "true", id="ui"),
        param("AIPERF_SERVICE_HEARTBEAT_INTERVAL", "7", id="service"),
        param("AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES", "1000", id="session_cache"),
        param("AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID", "true", id="dynamo_session_header"),
        param("AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID", "true", id="smg_routing_header"),
        param("AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID", "true", id="session_id_header"),
        param("AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID", "false", id="affinity_header"),
        param("AIPERF_HTTP_TRUST_ENV", "true", id="trust_env"),
        param("AIPERF_HTTP_SSL_VERIFY", "false", id="ssl_verify"),
        param("AIPERF_HTTP_IP_VERSION", "6", id="ip_version"),
        param("AIPERF_HTTP_SO_RCVBUF", "65536", id="socket_buffer"),
        param("AIPERF_WORKER_MAX_WORKERS_CAP", "256", id="max_workers_cap"),
        param("AIPERF_WORKER_CPU_UTILIZATION_FACTOR", "0.5", id="cpu_utilization"),
        param("AIPERF_WORKER_HEALTH_CHECK_INTERVAL", "9", id="health_check_interval"),
        param("AIPERF_RECORD_PROCESSOR_SCALE_FACTOR", "8", id="processor_scale"),
        param("AIPERF_RECORD_CHECKPOINT_INTERVAL", "0", id="checkpoint_interval"),
        param("AIPERF_DATASET_MMAP_CACHE_ENABLED", "false", id="mmap_cache"),
        param("AIPERF_DATASET_MMAP_BASE_PATH", "/scratch/mmap", id="mmap_base_path"),
        param("AIPERF_DATASET_PUBLIC_DATASET_TIMEOUT", "900", id="dataset_timeout"),
        param("AIPERF_DATASET_DOWNLOAD_MAX_RETRIES", "3", id="dataset_retries"),
        param("AIPERF_TOKENIZER_PRELOAD_TIMEOUT", "600", id="tokenizer_preload"),
        param("AIPERF_METRICS_EXPORT_FLUSH_INTERVAL", "5", id="export_flush"),
    ],
)  # fmt: skip
def test_canonical_sha256_operational_env_var_does_not_change_hash(
    monkeypatch: pytest.MonkeyPatch, submission_config: Path, env_var: str, value: str
) -> None:
    default_hash = _hash_with_env(monkeypatch, submission_config, {})
    changed_hash = _hash_with_env(monkeypatch, submission_config, {env_var: value})
    assert changed_hash == default_hash


@pytest.mark.parametrize(
    "flags",
    [
        param({"workers_max": 7}, id="workers_max"),
        param({"record_processor_service_count": 3}, id="record_processors"),
        param({"wait_for_model_timeout": 600.0}, id="wait_for_model_timeout"),
        param({"session_header": "X-Session-ID"}, id="session_header"),
        param({"wait_for_model_timeout": 600.0, "wait_for_model_interval": 1.0, "wait_for_model_mode": "models"}, id="wait_for_model_all"),
    ],
)  # fmt: skip
def test_canonical_sha256_client_sizing_flags_do_not_change_hash(
    submission_config: Path, reference_hash: str, flags: dict[str, Any]
) -> None:
    assert _offline_hash(submission_config, **flags) == reference_hash


def test_build_final_config_free_environment_value_is_recorded(
    monkeypatch: pytest.MonkeyPatch, submission_config: Path
) -> None:
    monkeypatch.setenv("AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID", "true")
    monkeypatch.setattr(
        final_config_module, "Environment", environment_module._Environment()
    )
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )
    free_http = final_config["free"]["environment"]["HTTP"]
    assert free_http["X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"] is True
    assert (
        "X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"
        not in (final_config["environment"]["HTTP"])
    )
    assert "CONNECTION_LIMIT" in final_config["environment"]["HTTP"]


def test_free_environment_settings_name_declared_settings() -> None:
    for group, names in FREE_ENVIRONMENT_SETTINGS.items():
        declared = type(getattr(environment_module.Environment, group)).model_fields
        assert set(names) <= set(declared), group


def test_build_final_config_records_free_values_and_masks_them(
    submission_config: Path,
) -> None:
    run = resolve_run_offline(
        CLIConfig(
            config_file=submission_config,
            urls=["http://user:pw@host:1"],
            model_names=["my-model"],
            concurrency=64,
            workers_max=7,
            wait_for_model_timeout=600.0,
        )
    )
    final_config = build_final_config(run)

    assert final_config["canon_version"] == CANON_VERSION
    free = final_config["free"]
    assert free["model_names"] == ["my-model"]
    assert free["concurrency"] == {"profiling": 64}
    assert free["credential_headers"] == []
    assert free["runtime"]["workers"] == 7
    assert free["endpoint"]["wait_for_model_timeout"] == 600.0
    assert free["environment"]["WORKER"]["SESSION_CACHE_MAX_ENTRIES"] == 100_000
    config = final_config["config"]
    assert config["endpoint"]["urls"] == FREE_FIELD_SENTINEL
    assert config["endpoint"]["wait_for_model_timeout"] == FREE_FIELD_SENTINEL
    assert config["runtime"]["workers"] == FREE_FIELD_SENTINEL
    assert config["models"]["items"][0]["name"] == FREE_FIELD_SENTINEL
    assert config["phases"][0]["concurrency"] == FREE_FIELD_SENTINEL
    assert "artifacts" not in config
    assert "SESSION_CACHE_MAX_ENTRIES" not in final_config["environment"]["WORKER"]
    assert "user:pw@host" not in orjson.dumps(final_config).decode()


def test_build_final_config_captures_scenario_fill_ins_and_loop_rules(
    submission_config: Path,
) -> None:
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )

    assert final_config["random_seed"] == 42
    assert final_config["config"]["datasets"][0]["cache_bust"] == {
        "target": "first_turn_prefix"
    }
    assert final_config["config"]["phases"][0]["timing_mode"] == "agentic_replay"
    assert final_config["scenario"]["name"] == "agentperf-v2"
    assert final_config["scenario"]["loop"]["burn_in_seconds"] == 900
    assert "ZMQ" not in final_config["environment"]
    assert "AGENTX" in final_config["environment"]
    assert final_config["plugins"][0]["name"] == "aiperf"


def _profile_run(tmp_path: Path, config_path: Path, **flags: Any) -> BenchmarkRun:
    """Resolve ``config_path`` through the full profile resolver chain."""
    from aiperf.cli_runner import _make_benchmark_run
    from aiperf.config.flags.resolver import resolve_config
    from aiperf.config.loader import build_benchmark_plan
    from aiperf.orchestrator.orchestrator import resolve_run_seed

    cli_config = CLIConfig(
        config_file=config_path,
        urls=["http://bench-host:8000"],
        model_names=["served"],
        concurrency=32,
        artifact_directory=tmp_path / "artifacts",
        **flags,
    )
    plan = build_benchmark_plan(resolve_config(cli_config, config_path))
    run = _make_benchmark_run(
        plan.configs[0],
        random_seed=resolve_run_seed(plan, plan.variations[0]),
        variables=plan.variables,
    )
    build_default_resolver_chain().resolve_all(run)
    return run


def test_final_config_resolver_profile_path_matches_offline_hash(
    tmp_path: Path, submission_config: Path, reference_hash: str
) -> None:
    run = _profile_run(tmp_path, submission_config)

    assert run.resolved.final_config_sha256 == reference_hash
    written = yaml.safe_load(
        (run.artifact_dir / FINAL_CONFIG_FILENAME).read_text(encoding="utf-8")
    )
    assert written["sha256"] == reference_hash
    assert canonical_sha256(written) == reference_hash
    assert _final_config_metadata(run) == {
        "final_config_sha256": reference_hash,
        "final_config_canon_version": CANON_VERSION,
        "final_config_expected_sha256": None,
        "final_config_match": None,
    }


def test_expected_final_config_sha256_matching_run_reports_match(
    tmp_path: Path, reference_hash: str
) -> None:
    config_path = _write_config(
        tmp_path, _set("expectedFinalConfigSha256", value=reference_hash)
    )
    assert _offline_hash(config_path) == reference_hash

    run = _profile_run(tmp_path, config_path)

    assert run.resolved.final_config_match is True
    assert _final_config_metadata(run)["final_config_match"] is True
    assert _final_config_metadata(run)["final_config_expected_sha256"] == (
        reference_hash
    )


def test_expected_final_config_sha256_changed_run_reports_mismatch_and_still_resolves(
    tmp_path: Path, reference_hash: str
) -> None:
    config_path = _write_config(
        tmp_path, _set("expectedFinalConfigSha256", value=reference_hash)
    )

    run = _profile_run(tmp_path, config_path, extra_inputs={"temperature": 0.0})

    assert run.resolved.final_config_sha256 != reference_hash
    assert run.resolved.final_config_match is False
    assert _final_config_metadata(run)["final_config_match"] is False
    assert (run.artifact_dir / FINAL_CONFIG_FILENAME).exists()


@pytest.mark.parametrize(
    "expected, errors, metric_overflows, skipped_overflows, unfinished, reasons",
    [
        param("reference", 0, 0, 0, 0, [], id="valid"),
        param(None, 0, 0, 0, 0, ["final_config_unverified"], id="unverified"),
        param("0" * 64, 0, 0, 0, 0, ["final_config_mismatch"], id="mismatch"),
        param("reference", 10, 10, 0, 0, [], id="metric_path_overflows_at_limit"),
        param("reference", 20, 20, 0, 0, ["context_overflow_rate_exceeded"], id="metric_path_overflows_above_limit"),
        param("reference", 0, 0, 10, 0, [], id="skip_path_overflows_at_limit"),
        param("reference", 0, 0, 11, 0, ["context_overflow_rate_exceeded"], id="skip_path_overflows_above_limit"),
        param("reference", 1, 0, 0, 0, [], id="errors_at_limit"),
        param("reference", 5, 0, 0, 0, ["error_rate_exceeded"], id="errors_above_limit"),
        param("reference", 0, 0, 0, 2, ["slices_unfinished"], id="slices_unfinished"),
    ],
)  # fmt: skip
def test_metrics_json_export_agentperf_v2_submission_verdict(
    tmp_path: Path,
    reference_hash: str,
    expected: str | None,
    errors: int,
    metric_overflows: int,
    skipped_overflows: int,
    unfinished: int,
    reasons: list[str],
) -> None:
    from aiperf.common.enums import GenericMetricUnit
    from aiperf.common.models import MetricResult, ProfileResults
    from aiperf.exporters.exporter_config import ExporterConfig
    from aiperf.exporters.metrics_json_exporter import MetricsJsonExporter

    edit = (
        None
        if expected is None
        else _set(
            "expectedFinalConfigSha256",
            value=reference_hash if expected == "reference" else expected,
        )
    )
    run = _profile_run(tmp_path, _write_config(tmp_path, edit))
    records = [
        MetricResult(
            tag=tag, header=tag, unit=GenericMetricUnit.REQUESTS, avg=avg, count=1
        )
        for tag, avg in (
            ("request_count", 1000.0),
            ("error_request_count", float(errors)),
            ("context_overflow_count", float(metric_overflows)),
        )
    ]
    results = ProfileResults(
        records=records,
        completed=1000,
        start_ns=1,
        end_ns=2,
        context_overflow_count=skipped_overflows,
        unfinished_slices=unfinished,
        finish_reason_counts={"stop": 990, "length": 10},
    )
    exporter = MetricsJsonExporter(
        ExporterConfig(results=results, cfg=run.cfg, telemetry_results=None, run=run)
    )

    metadata = orjson.loads(exporter._generate_content())["metadata"]

    assert metadata["unfinished_slices"] == unfinished
    assert metadata["finish_reason_counts"] == {"length": 10, "stop": 990}
    assert metadata["submission_valid"] is (not reasons)
    assert metadata.get("submission_invalid_reasons", []) == reasons


def test_final_config_metadata_without_resolved_hash_is_empty() -> None:
    assert _final_config_metadata(None) == {}


@pytest.mark.parametrize(
    "edit, warns",
    [
        param(None, True, id="unpinned"),
        param(_set("dataset", "revision", value="0123456789abcdef0123456789abcdef01234567"), False, id="commit_and_sha256"),
    ],
)  # fmt: skip
def test_run_hash_unpinned_dataset_warns_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], edit: Edit | None, warns: bool
) -> None:
    from aiperf.config.cli_runner import run_hash

    def pin(benchmark: dict[str, Any]) -> None:
        benchmark["dataset"]["sha256"] = "ab" * 32
        if edit is not None:
            edit(benchmark)

    config_path = _write_config(tmp_path, pin if edit is not None else None)
    run_hash(
        config_file=config_path, url=None, model=None, concurrency=None, output=None
    )

    captured = capsys.readouterr()
    assert len(captured.out.strip()) == 64
    assert ("not pinned" in captured.err) is warns


def test_resolve_run_offline_sweep_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    with pytest.raises(ValueError, match="exactly one run"):
        resolve_run_offline(CLIConfig(config_file=config_path, num_profile_runs=3))


def test_resolve_run_offline_without_seed_raises(tmp_path: Path) -> None:
    config = copy.deepcopy(SUBMISSION_CONFIG)
    del config["randomSeed"]
    config_path = tmp_path / "submission.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="randomSeed must be set"):
        resolve_run_offline(CLIConfig(config_file=config_path))


def test_resolve_run_offline_without_tokenizer_name_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, _set("tokenizer", value=None))
    with pytest.raises(ValueError, match="tokenizer.name must be set"):
        resolve_run_offline(CLIConfig(config_file=config_path))


def test_build_final_config_multi_run_trial_does_not_match_reference(
    submission_config: Path, reference_hash: str
) -> None:
    run = resolve_run_offline(CLIConfig(config_file=submission_config))
    run.sweep_id = "multi-run"
    final_config = build_final_config(run)
    assert final_config["single_run"] is False
    assert canonical_sha256(final_config) != reference_hash


def test_build_final_config_credential_headers_are_free_by_name(
    tmp_path: Path, reference_hash: str
) -> None:
    edit = _set("endpoint", "headers", value={"Authorization": "Bearer secret"})
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=_write_config(tmp_path, edit)))
    )
    assert canonical_sha256(final_config) == reference_hash
    assert final_config["free"]["credential_headers"] == ["Authorization"]
    assert "Bearer secret" not in orjson.dumps(final_config).decode()


def test_build_final_config_dotenv_extras_are_not_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, submission_config: Path
) -> None:
    default_hash = _hash_with_env(monkeypatch, submission_config, {})
    env_dir = tmp_path / "cwd"
    env_dir.mkdir()
    (env_dir / ".env").write_text(
        "HF_TOKEN=hf_supersecret\nAIPERF_HF_TOKEN=hf_secret123\n", encoding="utf-8"
    )
    monkeypatch.chdir(env_dir)

    assert _hash_with_env(monkeypatch, submission_config, {}) == default_hash
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )
    assert "secret" not in orjson.dumps(final_config).decode()


def test_canonical_sha256_dotenv_group_override_changes_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, submission_config: Path
) -> None:
    default_hash = _hash_with_env(monkeypatch, submission_config, {})
    env_dir = tmp_path / "cwd"
    env_dir.mkdir()
    (env_dir / ".env").write_text(
        'AIPERF_AGENTX={"CONTEXT_OVERFLOW_SUBSTRINGS": ["error"]}\n', encoding="utf-8"
    )
    monkeypatch.chdir(env_dir)

    assert _hash_with_env(monkeypatch, submission_config, {}) != default_hash


def test_build_final_config_commit_is_recorded_but_not_hashed(
    monkeypatch: pytest.MonkeyPatch, submission_config: Path, reference_hash: str
) -> None:
    import aiperf

    monkeypatch.setattr(aiperf, "__commit_sha__", "0123456789ab")
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )
    assert final_config["info"]["aiperf_commit"] == "0123456789ab"
    assert final_config["info"]["cpu_count"] == os.cpu_count()
    assert canonical_sha256(final_config) == reference_hash


def test_build_final_config_part_sha256_covers_each_hashed_block(
    submission_config: Path, reference_hash: str
) -> None:
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )
    parts = final_config["info"]["part_sha256"]

    assert set(parts) == {"config", "environment", "build", "run"}
    assert parts == part_sha256(final_config)
    assert canonical_sha256(final_config) == reference_hash


@pytest.mark.parametrize(
    "key, changed_part",
    [
        param("config", "config", id="config"),
        param("environment", "environment", id="environment"),
        param("plugins", "build", id="plugins"),
        param("aiperf", "build", id="aiperf_build"),
        param("random_seed", "run", id="seed"),
    ],
)  # fmt: skip
def test_part_sha256_changed_block_changes_only_its_part(
    submission_config: Path, key: str, changed_part: str
) -> None:
    final_config = build_final_config(
        resolve_run_offline(CLIConfig(config_file=submission_config))
    )
    edited = {**final_config, key: {"edited": True}}

    before, after = part_sha256(final_config), part_sha256(edited)

    assert {name for name in before if before[name] != after[name]} == {changed_part}
    assert canonical_sha256(edited) != canonical_sha256(final_config)


def _write_package(package_dir: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = package_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return package_dir


PACKAGE_FILES = {
    "__init__.py": "",
    "plugin/plugins.yaml": "agentperf_v2: {hf_dataset_name: org/agentperf-v2}\n",
}


@pytest.mark.parametrize(
    "name, text, changes",
    [
        param("plugin/plugins.yaml", "agentperf_v2: {hf_dataset_name: other/x}\n", True, id="plugin_registry"),
        param("module.py", "x = 1\n", True, id="new_module"),
        param("_build_info.py", 'COMMIT_SHA = "abc"\n', False, id="build_info"),
        param("__pycache__/module.cpython-311.pyc", "bytecode", False, id="pycache"),
        param("ui/app.js", "console.log(1)", False, id="ui_asset"),
        param("README.md", "notes", False, id="docs"),
    ],
)  # fmt: skip
def test_package_files_sha256_tracks_code_and_package_data(
    tmp_path: Path, name: str, text: str, changes: bool
) -> None:
    base = package_files_sha256(_write_package(tmp_path / "a", PACKAGE_FILES))
    edited = package_files_sha256(
        _write_package(tmp_path / "b", {**PACKAGE_FILES, name: text})
    )
    assert (edited != base) is changes


@pytest.mark.parametrize(
    "edit",
    [
        param(_set("endpoint", "extra", value={"max_tokens": 4096}), id="max_tokens"),
        param(_set("endpoint", "extra", value={"stop": ["</answer>"]}), id="stop"),
        param(_set("endpoint", "extra", value={"ignore_eos": True}), id="ignore_eos"),
        param(_set("dataset", "osl", value=2048), id="dataset_osl"),
        param(_set("endpoint", "type", value="messages"), id="messages_endpoint"),
    ],
)  # fmt: skip
def test_agentperf_v2_output_length_settings_run_but_change_the_hash(
    tmp_path: Path, reference_hash: str, edit: Edit
) -> None:
    config_path = _write_config(tmp_path, edit)

    run = resolve_run_offline(CLIConfig(config_file=config_path))

    assert run.resolved.scenario_outcome.submission_valid is True
    assert canonical_sha256(build_final_config(run)) != reference_hash


@pytest.mark.parametrize("unsafe_override", [False, True])
def test_agentperf_v2_rule_violations_run_but_are_not_a_submission(
    tmp_path: Path, unsafe_override: bool
) -> None:
    config_path = _write_config(tmp_path)

    run = resolve_run_offline(
        CLIConfig(
            config_file=config_path,
            streaming=False,
            unsafe_override=unsafe_override,
        )
    )

    outcome = run.resolved.scenario_outcome
    assert outcome.submission_valid is False
    assert outcome.submission_invalid_reasons == [SCENARIO_RULES_VIOLATED_REASON]
    assert run.cfg.endpoint.streaming is False
    assert outcome.violations


@pytest.mark.parametrize(
    "scenario, error",
    [
        param("agentperf-v2", "exactly one run", id="agentperf_v2_sweep_builds"),
        param("inferencex-agentx-mvp", "does not support parameter sweeps", id="blocking_scenario_rejects_sweep"),
    ],
)  # fmt: skip
def test_scenario_sweep_is_rejected_only_by_blocking_scenarios(
    tmp_path: Path, scenario: str, error: str
) -> None:
    config_path = _write_config(tmp_path, _set("scenario", value=scenario))

    # `aiperf config hash` refuses every sweep; the error shows how far the
    # config got before that.
    with pytest.raises(ValueError, match=error):
        resolve_run_offline(CLIConfig(config_file=config_path, concurrency=[1, 2]))


def test_blocking_scenario_rule_break_still_stops_without_override(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path, _set("scenario", value="inferencex-agentx-mvp")
    )

    with pytest.raises(ScenarioLockError):
        resolve_run_offline(CLIConfig(config_file=config_path, streaming=False))


def test_agentperf_v2_warmup_isolation_cache_bust_runs_but_is_not_a_submission(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        _set("dataset", "cacheBust", value={"target": "warmup_isolation_first_turn"}),
    )

    run = resolve_run_offline(CLIConfig(config_file=config_path))

    outcome = run.resolved.scenario_outcome
    assert outcome.submission_valid is False
    assert outcome.submission_invalid_reasons == [SCENARIO_RULES_VIOLATED_REASON]


@pytest.mark.parametrize(
    "config_path",
    [param(None, id="test_config"), *(param(path, id=path.name) for path in SUBMISSION_CONFIG_EXAMPLES)],
)  # fmt: skip
def test_submission_config_examples_validate_and_hash_free_fields_away(
    config_path: Path | None, tmp_path: Path
) -> None:
    if config_path is None:
        config_path = _write_config(tmp_path)
    assert validate_config_file(config_path) == []
    assert _offline_hash(config_path) == _offline_hash(
        config_path,
        urls=["http://other:1"],
        model_names=["other"],
        concurrency=99,
    )
