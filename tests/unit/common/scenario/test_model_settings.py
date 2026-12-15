# SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from importlib import resources
from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.common.environment import Environment
from aiperf.common.scenario import ScenarioLockError, apply_scenario, model_settings
from aiperf.common.scenario.agentperf_v2 import AGENTPERF_V2
from aiperf.common.scenario.model_settings import (
    SAMPLING_FIELDS,
    ModelSettings,
    load_model_settings,
    model_settings_record,
)
from aiperf.config.config import BenchmarkConfig
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader, DagLoadError
from aiperf.metrics.loop_grading import DEFAULT_LEVELS

SETTINGS_DIR = AGENTPERF_V2.model_settings_dir
SETTINGS_FILES = sorted(
    file.name.removesuffix(".json")
    for file in (resources.files("aiperf.common.scenario") / SETTINGS_DIR).iterdir()
    if file.name.endswith(".json")
)
KIMI_SAMPLING = load_model_settings(SETTINGS_DIR, "kimi-k3.1-pro").sampling


NEUTRAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def build_run(
    subset: str | None = "kimi-k3.1-pro/sets",
    extra: dict[str, Any] | None = None,
    unsafe_override: bool = False,
    *,
    server_token_count: bool = True,
    phase: dict[str, Any] | None = None,
    warmup: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> BenchmarkRun:
    """An agentperf-v2 run of the published dataset, or of a file of the user's own when ``subset`` is None."""
    dataset: dict[str, Any] = (
        {"name": "main", "type": "public", "dataset": "agentperf_v2", "hf_subset": subset}
        if subset
        else {"name": "main", "type": "file", "path": "own.dag.jsonl", "format": "dag_jsonl"}
    )  # fmt: skip
    body = {
        "models": ["served-model"],
        "endpoint": {
            "urls": ["http://localhost:8000/v1/chat/completions"],
            "type": "chat",
            "streaming": True,
            "use_server_token_count": server_token_count,
            "extra": extra or {},
        },
        "datasets": [dataset | ({"system_prompt": system_prompt} if system_prompt else {})],
        "phases": [
            *([warmup] if warmup else []),
            {"name": "profiling", "type": "concurrency", "concurrency": 16, "duration": 7200}
            | (phase or {}),
        ],
        "scenario": "agentperf-v2",
        "unsafe_override": unsafe_override,
    }  # fmt: skip
    run = BenchmarkRun(
        benchmark_id="test-run",
        cfg=BenchmarkConfig.model_validate(body),
        artifact_dir=Path("/tmp/aiperf-model-settings-test"),
    )
    if subset is None:
        # The resolver chain, which these tests skip, detects a file's loader.
        run.resolved.dataset_types = {"main": "dag_jsonl"}
    return run


@pytest.mark.parametrize("model", SETTINGS_FILES)
def test_load_model_settings_every_file_loads_and_names_its_own_model(
    model: str,
) -> None:
    settings = load_model_settings(SETTINGS_DIR, model)

    assert settings.model == model
    assert settings.sampling.keys() == set(SAMPLING_FIELDS)
    # The file is the one place a model's levels are set, so none is left to the client's own.
    assert settings.checks.keys() == DEFAULT_LEVELS.keys()


@pytest.mark.parametrize("model", SETTINGS_FILES)
def test_load_model_settings_only_four_checks_flag_a_run(model: str) -> None:
    # More flags hide these four. Anything else is either a failure or a number.
    levels = load_model_settings(SETTINGS_DIR, model).checks

    flags = {name for name, level in levels.items() if (level.flag_below, level.flag_above) != (None, None)}  # fmt: skip
    assert flags == {"throughput_collapse", "cache_misses", "failed_requests", "output_vs_recorded"}  # fmt: skip


def test_load_model_settings_model_without_a_file_has_none() -> None:
    assert load_model_settings(SETTINGS_DIR, "no-such-model") is None


def test_apply_scenario_sends_the_models_sampling_fields() -> None:
    run = build_run()

    outcome = apply_scenario(run)

    assert KIMI_SAMPLING.items() <= run.cfg.endpoint.extra.items()
    assert outcome.submission_valid is True


def test_apply_scenario_extra_input_equal_to_the_pinned_value_is_accepted() -> None:
    run = build_run(extra={"temperature": KIMI_SAMPLING["temperature"]})

    assert apply_scenario(run).submission_valid is True


def test_apply_scenario_extra_input_that_differs_from_a_pinned_value_is_refused() -> (
    None
):
    with pytest.raises(ScenarioLockError, match="temperature"):
        apply_scenario(build_run(extra={"temperature": 0.5}))


def test_apply_scenario_unsafe_override_keeps_the_users_value_and_invalidates() -> None:
    run = build_run(extra={"temperature": 0.5}, unsafe_override=True)

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["temperature"] == 0.5
    assert outcome.submission_valid is False
    assert "unsafe_override" in outcome.submission_invalid_reasons


@pytest.mark.parametrize(
    "subset",
    [
        param("no-such-model/sets", id="model-with-no-settings-file"),
        param(None, id="a-file-of-the-users-own"),
    ],
)  # fmt: skip
def test_apply_scenario_no_settings_file_runs_as_an_invalid_submission(
    subset: str | None,
) -> None:
    run = build_run(subset=subset)

    outcome = apply_scenario(run)

    assert "temperature" not in run.cfg.endpoint.extra
    assert outcome.submission_valid is False
    assert "model_settings_missing" in outcome.submission_invalid_reasons


@pytest.mark.parametrize(
    "field",
    [
        param("max_completion_tokens", id="the-turns-own-cap"),
        param("max_tokens", id="a-second-cap"),
        param("max_output_tokens", id="a-cap-under-another-endpoints-name"),
        param("stop", id="a-stop-string"),
        param("stream", id="streaming"),
        param("logit_bias", id="a-bias-on-the-end-token"),
        param("guided_choice", id="constrained-decoding"),
    ],
)  # fmt: skip
def test_apply_scenario_extra_input_the_scenario_does_not_allow_is_refused(
    field: str,
) -> None:
    with pytest.raises(ScenarioLockError, match=f"extra_inputs.{field}"):
        apply_scenario(build_run(extra={field: 8}))


DEEPSEEK = "deepseek-v4.1-flash-1017/sets"
THINKING = {"thinking": True, "reasoning_effort": "max"}


def test_apply_scenario_chat_template_kwargs_the_model_lists_are_kept() -> None:
    run = build_run(subset=DEEPSEEK, extra={"chat_template_kwargs": THINKING})

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["chat_template_kwargs"] == THINKING
    assert outcome.submission_valid is True


@pytest.mark.parametrize(
    "subset,given",
    [
        param(DEEPSEEK, {"thinking": False}, id="reasoning-turned-off"),
        param(DEEPSEEK, {"thinking": True, "reasoning_effort": "low"}, id="a-lower-effort"),
        param(DEEPSEEK, {"thinking": True}, id="part-of-a-listed-value"),
        param(DEEPSEEK, {"thinking": 1, "reasoning_effort": "max"}, id="a-number-where-true-is-listed"),
        param(DEEPSEEK, {"thinking": 1.0, "reasoning_effort": "max"}, id="a-float-where-true-is-listed"),
        param(DEEPSEEK, None, id="null"),
        param("kimi-k3.1-pro/sets", None, id="null-for-a-model-that-lists-none"),
        param("kimi-k3.1-pro/sets", THINKING, id="a-model-that-lists-none"),
    ],
)  # fmt: skip
def test_apply_scenario_chat_template_kwargs_the_model_does_not_list_are_refused(
    subset: str, given: dict[str, Any] | None
) -> None:
    run = build_run(subset=subset, extra={"chat_template_kwargs": given})

    with pytest.raises(ScenarioLockError, match="extra_inputs.chat_template_kwargs"):
        apply_scenario(run)


def test_apply_scenario_chat_template_kwargs_with_their_keys_in_another_order_are_kept() -> (
    None
):
    reordered = {"reasoning_effort": "max", "thinking": True}
    run = build_run(subset=DEEPSEEK, extra={"chat_template_kwargs": reordered})

    assert apply_scenario(run).submission_valid is True


def test_apply_scenario_unlisted_chat_template_kwargs_run_as_invalid_with_the_override() -> (
    None
):
    off = {"chat_template_kwargs": {"thinking": False}}
    run = build_run(subset=DEEPSEEK, extra=off, unsafe_override=True)

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["chat_template_kwargs"] == {"thinking": False}
    assert outcome.submission_invalid_reasons == ["unsafe_override"]


def test_apply_scenario_chat_template_kwargs_for_a_model_with_no_settings_are_kept() -> (
    None
):
    run = build_run(subset="minimax-m4/sets", extra={"chat_template_kwargs": THINKING})

    apply_scenario(run)

    assert run.cfg.endpoint.extra["chat_template_kwargs"] == THINKING


def test_apply_scenario_sampling_field_for_a_model_with_no_settings_is_kept() -> None:
    # MiniMax has no settings file yet, so whoever tries it sets its sampling by hand.
    run = build_run(subset="minimax-m4/sets", extra={"temperature": 1.0, "top_p": 0.95})

    apply_scenario(run)

    assert run.cfg.endpoint.extra == {"temperature": 1.0, "top_p": 0.95}


def test_apply_scenario_endpoint_type_other_than_chat_is_refused() -> None:
    run = build_run()
    run.cfg.endpoint.type = "responses"

    with pytest.raises(ScenarioLockError, match="--endpoint-type"):
        apply_scenario(run)


def test_load_model_settings_name_that_is_not_a_plain_folder_has_none() -> None:
    assert load_model_settings(SETTINGS_DIR, "../agentperf_v2_models/ergo") is None


def test_apply_scenario_another_way_of_writing_a_pinned_value_is_sent_as_given() -> (
    None
):
    # TensorRT-LLM takes top_k 0 for "no limit" and refuses the -1 that SGLang needs.
    run = build_run(extra={"top_k": 0})

    outcome = apply_scenario(run)

    assert run.cfg.endpoint.extra["top_k"] == 0
    assert outcome.submission_valid is True


def test_apply_scenario_value_the_settings_do_not_accept_is_still_refused() -> None:
    # The refusal names the other value a server may need, so a TensorRT-LLM submitter learns of it here.
    with pytest.raises(ScenarioLockError, match="top_k=-1 .*; 0 is accepted too"):
        apply_scenario(build_run(extra={"top_k": 40}))


def test_model_settings_alternative_for_a_field_that_is_not_set_is_refused() -> None:
    with pytest.raises(ValueError, match="sampling_also_accepted"):
        ModelSettings(model="m", sampling=NEUTRAL_SAMPLING, sampling_also_accepted={"top_n": [0]})  # fmt: skip


@pytest.mark.parametrize(
    ("change", "said"),
    [
        param({"min_p": None}, "missing min_p", id="one-field-left-out"),
        param({"top_a": 0.0}, "not a sampling field: top_a", id="a-field-of-its-own"),
    ],
)  # fmt: skip
def test_model_settings_file_that_does_not_set_exactly_the_sampling_fields_is_refused(
    change: dict[str, Any], said: str
) -> None:
    # --extra-inputs may hold the seven fields and no others: a file must pin each one, and only those.
    sampling = {k: v for k, v in (NEUTRAL_SAMPLING | change).items() if v is not None}

    with pytest.raises(ValueError, match=said):
        ModelSettings(model="m", sampling=sampling)


def test_load_model_settings_check_that_does_not_exist_is_refused_when_the_file_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Found before the run starts, not when it is graded at its end.
    (tmp_path / "some-model.json").write_bytes(
        orjson.dumps(
            {
                "model": "some-model",
                "sampling": NEUTRAL_SAMPLING,
                "checks": {"reply_at_cap": {"flag_above": 1}},
            }
        )
    )
    monkeypatch.setattr(model_settings, "_settings_file", lambda _, model: tmp_path / f"{model}.json")  # fmt: skip

    with pytest.raises(ValueError, match="checks that do not exist: reply_at_cap"):
        load_model_settings("agentperf_v2_models", "some-model")


def test_apply_scenario_boolean_given_for_a_pinned_number_is_refused() -> None:
    # True equals 1.0 in Python, so a plain comparison would let it pass as the pinned temperature.
    with pytest.raises(ScenarioLockError, match="temperature"):
        apply_scenario(build_run(extra={"temperature": True}))


def test_dag_loader_pinned_field_on_a_turn_gives_way_to_the_pinned_value(
    tmp_path: Path,
) -> None:
    turn = {
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 32_768,
        "extra": {"temperature": 0.6, "reasoning_effort": "max"},
    }
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    conversation = DagJsonlLoader(filename=dataset, run=build_run()).load()[0]

    # A turn's fields are merged over the run's on the wire; the recorded reasoning field still is.
    assert conversation.turns[0].extra_body == {"reasoning_effort": "max"}


def test_dag_loader_run_with_no_model_settings_keeps_a_turns_fields(
    tmp_path: Path,
) -> None:
    turn = {
        "messages": [{"role": "user", "content": "hello"}],
        "extra": {"temperature": 0.6},
    }
    dataset = tmp_path / "own.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    conversation = DagJsonlLoader(filename=dataset, run=build_run(subset=None)).load()[
        0
    ]

    assert conversation.turns[0].extra_body == {"temperature": 0.6}


def test_apply_scenario_export_level_that_writes_no_per_request_file_is_refused() -> (
    None
):
    run = build_run()
    run.cfg.artifacts.records = False

    with pytest.raises(ScenarioLockError, match="--export-level"):
        apply_scenario(run)


@pytest.mark.parametrize(
    ("max_tokens", "sent"),
    [
        param(32_768, 32_768, id="under-the-cap-is-kept"),
        param(131_072, 131_072, id="at-the-cap-is-kept"),
        param(500_000, 131_072, id="over-the-cap-is-held-to-it"),
    ],
)  # fmt: skip
def test_dag_loader_turns_output_cap_is_held_to_the_models_maximum(
    tmp_path: Path, max_tokens: int, sent: int
) -> None:
    turn = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": max_tokens}  # fmt: skip
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    conversation = DagJsonlLoader(filename=dataset, run=build_run()).load()[0]

    assert conversation.turns[0].max_tokens == sent


def test_dag_loader_run_with_no_model_settings_keeps_a_turns_output_cap(
    tmp_path: Path,
) -> None:
    turn = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 500_000}
    dataset = tmp_path / "own.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    conversation = DagJsonlLoader(filename=dataset, run=build_run(subset=None)).load()[0]  # fmt: skip

    assert conversation.turns[0].max_tokens == 500_000


def test_dag_loader_cap_among_a_turns_extra_fields_is_dropped(tmp_path: Path) -> None:
    # It would replace the turn's own cap on the wire, past the maximum and past the record of what was sent.
    turn = {
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 32_768,
        "extra": {"max_completion_tokens": 500_000, "reasoning_effort": "max"},
    }
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    loaded = DagJsonlLoader(filename=dataset, run=build_run()).load()[0].turns[0]

    assert (loaded.max_tokens, loaded.extra_body) == (32_768, {"reasoning_effort": "max"})  # fmt: skip


def test_apply_scenario_cap_on_recorded_pauses_is_refused() -> None:
    # The loop replays each recorded pause as it was; a cap would shorten the workload.
    run = build_run(subset=None)
    run.cfg.get_default_dataset().inter_turn_delay_cap_seconds = 5.0

    with pytest.raises(ScenarioLockError, match="--inter-turn-delay-cap-seconds"):
        apply_scenario(run)


@pytest.mark.parametrize(
    ("setting", "flag"),
    [
        param({"system_prompt": "Be brief."}, "--system-prompt", id="system-prompt"),
        param({"phase": {"cancellation": {"rate": 30.0, "delay": 0.5}}}, "--request-cancellation-rate", id="cancellation"),
        param({"phase": {"concurrency_ramp": {"duration": 600.0}}}, "--concurrency-ramp-duration", id="ramp"),
        param({"phase": {"agentic_cache_warmup_duration": 600.0}}, "--agentic-cache-warmup-duration", id="cache-warmup"),
        param({"phase": {"requests": 200}}, "--request-count", id="request-count"),
        param({"phase": {"sessions": 3}}, "--conversation-num", id="session-count"),
        param(
            {"warmup": {"name": "warmup", "kind": "warmup", "type": "concurrency", "requests": 100, "concurrency": 16}},
            "--warmup-*",
            id="warmup-phase",
        ),
    ],
)  # fmt: skip
def test_apply_scenario_setting_that_changes_what_is_sent_or_when_is_refused(
    setting: dict[str, Any], flag: str
) -> None:
    with pytest.raises(ScenarioLockError) as refused:
        apply_scenario(build_run(**setting))

    assert [violation.flag for violation in refused.value.violations] == [flag]


def test_apply_scenario_unsafe_override_lets_such_a_setting_run_as_invalid() -> None:
    outcome = apply_scenario(build_run(system_prompt="Be brief.", unsafe_override=True))

    assert outcome.submission_valid is False
    assert outcome.submission_invalid_reasons == ["unsafe_override"]


def test_apply_scenario_run_that_counts_tokens_itself_is_refused() -> None:
    with pytest.raises(ScenarioLockError) as refused:
        apply_scenario(build_run(server_token_count=False))

    assert [violation.flag for violation in refused.value.violations] == [
        "--use-server-token-count"
    ]


def test_dag_loader_turn_with_no_output_cap_is_refused_for_a_model_with_pinned_settings(
    tmp_path: Path,
) -> None:
    # The largest cap is four times the usual one: sending it for every such turn would change the replies.
    turn = {"messages": [{"role": "user", "content": "hello"}]}
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))

    with pytest.raises(DagLoadError, match="no max_tokens"):
        DagJsonlLoader(filename=dataset, run=build_run()).load()


def test_dag_loader_turn_field_that_replaces_one_passed_with_extra_inputs_is_warned_of(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Every Ergo turn carries its own chat_template_kwargs, which replaces the run's whole value on the wire.
    turn = {
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 32_768,
        "extra": {"chat_template_kwargs": {"enable_thinking": True}},
    }
    dataset = tmp_path / "sets.dag.jsonl"
    dataset.write_bytes(orjson.dumps({"session_id": "root", "turns": [turn]}))
    run = build_run(extra={"chat_template_kwargs": {"thinking": True}})

    DagJsonlLoader(filename=dataset, run=run).load()

    assert "the value passed with --extra-inputs is not sent on them" in caplog.text


def test_model_settings_record_gives_the_model_its_files_digest_and_what_was_sent() -> (
    None
):
    run = build_run(extra={"top_k": 0})
    apply_scenario(run)

    record = model_settings_record(run)

    assert record["model"] == "kimi-k3.1-pro"
    assert len(record["file_sha256"]) == 64
    # The accepted alternative the run sent, not the file's -1.
    assert record["sampling"]["top_k"] == 0
    assert record["sampling"]["temperature"] == 1.0
    assert record["max_output_tokens"] == 131_072


def test_model_settings_record_run_with_no_settings_file_has_none() -> None:
    run = build_run(subset="minimax-m4/sets")
    apply_scenario(run)

    assert model_settings_record(run) is None


@pytest.mark.parametrize(
    "group,setting,value",
    [
        param("LOOP", "MEASURE_WAIT_CAP_SECONDS", 7200.0, id="a-longer-limit-on-the-start"),
        param("LOOP", "MEASURE_WAIT_CAP_SECONDS", 600.0, id="a-shorter-limit-on-the-start"),
        param("AGENTX", "CONTEXT_OVERFLOW_RATE_LIMIT", 0.5, id="more-requests-refused-as-too-long"),
        param("AGENTX", "CONTEXT_OVERFLOW_SUBSTRINGS", ["no such error"], id="what-counts-as-too-long"),
        param("ENDPOINT", "FORCE_CONTENT_PARTS", True, id="the-form-of-a-message"),
        param("DAG", "FAIL_FAST", True, id="what-a-failed-subagent-stops"),
    ],
)  # fmt: skip
def test_apply_scenario_changed_setting_that_shapes_the_run_makes_it_invalid(
    monkeypatch: pytest.MonkeyPatch, group: str, setting: str, value: Any
) -> None:
    monkeypatch.setattr(getattr(Environment, group), setting, value)
    run = build_run()

    outcome = apply_scenario(run)

    assert outcome.submission_valid is False
    assert outcome.submission_invalid_reasons == [f"changed_setting:AIPERF_{group}_{setting}"]  # fmt: skip


def test_apply_scenario_limit_on_the_start_set_to_the_scenarios_own_leaves_the_run_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Environment.LOOP, "MEASURE_WAIT_CAP_SECONDS", 1800.0)

    assert apply_scenario(build_run()).submission_valid is True


def test_apply_scenario_setting_that_shapes_the_run_left_at_its_default_leaves_it_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Set, to the value it has anyway.
    default = list(Environment.AGENTX.CONTEXT_OVERFLOW_SUBSTRINGS)
    monkeypatch.setattr(Environment.AGENTX, "CONTEXT_OVERFLOW_SUBSTRINGS", default)

    assert apply_scenario(build_run()).submission_valid is True


def test_apply_scenario_changed_setting_that_does_not_shape_the_run_leaves_it_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The tutorial's own settings: a longer TCP timeout, a session cache cap and a routing header.
    monkeypatch.setattr(Environment.HTTP, "TCP_USER_TIMEOUT", 900_000)
    monkeypatch.setattr(Environment.WORKER, "SESSION_CACHE_MAX_ENTRIES", 64)
    monkeypatch.setattr(Environment.HTTP, "X_SMG_ROUTING_KEY_FROM_CORRELATION_ID", True)

    assert apply_scenario(build_run()).submission_valid is True


@pytest.mark.parametrize(
    ("subset", "reasons"),
    [
        param("kimi-k3.1-pro/sets", [], id="the-published-dataset"),
        param(None, ["dataset_not_published", "model_settings_missing"], id="a-file-of-the-users-own"),
    ],
)  # fmt: skip
def test_apply_scenario_run_of_a_file_of_the_users_own_runs_as_an_invalid_submission(
    subset: str | None, reasons: list[str]
) -> None:
    # Only the published dataset's loader checks each file against the dataset's manifest.
    outcome = apply_scenario(build_run(subset=subset))

    assert outcome.submission_invalid_reasons == reasons
    assert outcome.submission_valid is (not reasons)
