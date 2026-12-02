# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resolved final config of a run and its canonical hash.

A run's final config is everything that decides what the client sends and how
results are judged: the fully resolved ``BenchmarkConfig`` (after the scenario
and every other resolver have filled it in), the run seed, whether the run
stands alone or belongs to a sweep or multi-run, the effective scenario rules,
the ``AIPERF_*`` settings, the installed plugin packages and the aiperf build.

Free fields are values a submitter chooses for their own deployment. They are
replaced by :data:`FREE_FIELD_SENTINEL` in the hashed document, so their keys
stay but their values do not count, and their real values are kept under
``free``:

- ``endpoint.urls``
- ``models.items[*].name``
- ``concurrency`` of every profiling phase (``prefill_concurrency`` is hashed,
  since it changes client-side admission beyond the declared concurrency)
- ``datasets[*].path`` of a file dataset whose ``sha256`` pins its content
- the client sizing fields ``runtime.workers``, ``runtime.workers_min``,
  ``runtime.workers_per_pod``, ``runtime.record_processors`` and
  ``runtime.record_processors_per_pod``
- the server start-up wait ``endpoint.wait_for_model_{interval,mode,timeout}``
- the ``AIPERF_*`` settings in :data:`FREE_ENVIRONMENT_SETTINGS`: client
  resources, connectivity, local paths, setup timeouts and retries, reporting
  intervals and the session-affinity headers. New settings are hashed until
  they are listed there.

Fields that only affect display, logging, exports, telemetry or service
plumbing are left out of the hashed document: ``logging``, ``artifacts``,
``gpu_telemetry``, ``server_metrics``, ``mlflow``,
``wandb``, ``otel`` and the ``runtime`` API, UI, stats and IPC settings. So
are credentials: ``endpoint.api_key`` and the headers named in
:func:`aiperf.common.redact.is_credential_header_name`, whose names are kept
under ``free``. Every other header is hashed by name; the values of headers
that look sensitive are redacted before hashing. Run ids, timestamps, the CLI
command and ``run.resolved`` are never part of the document. The aiperf commit,
when the install records one, and the client's CPU count are kept under
``info``.

The hash is ``sha256(orjson.dumps(document, option=OPT_SORT_KEYS))`` over the
document without its ``free``, ``info`` and ``sha256`` keys. Two runs are the
same submission configuration exactly when their hashes match. For triage,
``info.part_sha256`` holds the same hash taken over each block on its own:
``config``, ``environment``, ``build`` (``aiperf`` and ``plugins``) and
``run`` (every other hashed key).
"""

from __future__ import annotations

import functools
import hashlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.common.environment import Environment
from aiperf.common.redact import is_credential_header_name

if TYPE_CHECKING:
    from aiperf.config.flags import CLIConfig
    from aiperf.config.resolution.plan import BenchmarkRun

__all__ = [
    "CANON_VERSION",
    "FINAL_CONFIG_FILENAME",
    "FREE_ENVIRONMENT_SETTINGS",
    "FREE_FIELD_SENTINEL",
    "UNHASHED_ENVIRONMENT_GROUPS",
    "build_final_config",
    "canonical_sha256",
    "package_files_sha256",
    "part_sha256",
    "resolve_run_offline",
    "write_final_config",
]

CANON_VERSION = 1
FINAL_CONFIG_FILENAME = "final_config.yaml"
FREE_FIELD_SENTINEL = "<free>"

# Settings groups that only steer service plumbing, display, export targets or
# Kubernetes. Every other group, including any added later, is hashed.
UNHASHED_ENVIRONMENT_GROUPS = frozenset(
    {
        "API_SERVER",
        "CHAT",
        "CLI_RUNNER",
        "COMPRESSION",
        "GPU",
        "LOGGING",
        "MLFLOW",
        "OPERATOR",
        "OTEL",
        "POD",
        "SERVER_METRICS",
        "SERVICE",
        "UI",
        "WANDB",
        "ZMQ",
    }
)

# Settings in an unhashed group that still change client behavior.
_HASHED_SETTINGS_IN_UNHASHED_GROUPS = {"SERVICE": ("DISABLE_UVLOOP",)}

# Settings a submitter tunes for their own host, network or server router.
# They do not change the request bodies, when requests are issued, how long a
# request waits before its bytes reach the server, or how results are counted,
# so their values are recorded under ``free`` and not hashed. The
# session-affinity headers are a stated exception, see below.
FREE_ENVIRONMENT_SETTINGS = {
    "DATASET": (
        # Local cache and scratch paths, and the mmap cache that only skips a
        # rebuild of byte-identical files.
        "MMAP_BASE_PATH",
        "MMAP_CACHE_DIR",
        "MMAP_CACHE_ENABLED",
        # Setup-time download and configuration timeouts and retries.
        "CATCH_UP_REQUEST_TIMEOUT",
        "CONFIGURATION_TIMEOUT",
        "DOWNLOAD_MAX_BACKOFF_SECONDS",
        "DOWNLOAD_MAX_RETRIES",
        "DOWNLOAD_RETRY_DELAY",
        "MEDIA_DOWNLOAD_TIMEOUT",
        "PUBLIC_DATASET_TIMEOUT",
        # Kubernetes dataset broadcast plumbing.
        "REBROADCAST_INTERVAL",
        "REBROADCAST_WINDOW",
        "STATE_POLL_INTERVAL",
    ),
    "HTTP": (
        # Connectivity to the submitter's endpoint: proxy, TLS, IP family,
        # socket buffers and dead-peer detection. Settings that decide how
        # often a request must reconnect or resolve DNS stay hashed
        # (FORCE_CLOSE, KEEPALIVE_TIMEOUT, USE_DNS_CACHE, TTL_DNS_CACHE): that
        # time falls inside measured latency. CONNECTION_LIMIT stays hashed as
        # the per-worker cap on open connections.
        "ENABLE_CLEANUP_CLOSED",
        "IP_VERSION",
        "METRICS_SCRAPE_READ_TIMEOUT",
        "SO_RCVBUF",
        "SO_SNDBUF",
        "SSL_VERIFY",
        "TCP_KEEPCNT",
        "TCP_KEEPIDLE",
        "TCP_KEEPINTVL",
        "TCP_USER_TIMEOUT",
        "TRUST_ENV",
        # Policy: session-affinity headers are the submitter's choice, since
        # the header a router reads depends on the serving stack. They do add
        # request headers. Each copies the correlation id already sent; the
        # Dynamo toggle also sends the parent session id of a subagent, which
        # the dataset's trajectory structure already defines.
        "X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID",
        "X_SESSION_AFFINITY_FROM_CORRELATION_ID",
        "X_SESSION_ID_FROM_CORRELATION_ID",
        "X_SMG_ROUTING_KEY_FROM_CORRELATION_ID",
    ),
    # Export flush cadence of the JSONL writers.
    "METRICS": ("EXPORT_FLUSH_INTERVAL",),
    "RECORD": (
        # Record-processor count per worker, export batching and reporting
        # cadence: client resources, not what is recorded.
        "CHECKPOINT_INTERVAL",
        "EXPORT_BATCH_SIZE",
        "PROCESSOR_SCALE_FACTOR",
        "PROGRESS_REPORT_INTERVAL",
        "RAW_EXPORT_BATCH_SIZE",
    ),
    # Setup-time tokenizer prefetch timeouts and retries.
    "TOKENIZER": (
        "DOWNLOAD_INITIAL_BACKOFF_SECONDS",
        "DOWNLOAD_MAX_BACKOFF_SECONDS",
        "DOWNLOAD_MAX_RETRIES",
        "DOWNLOAD_REQUEST_TIMEOUT_SECONDS",
        "PRELOAD_TIMEOUT",
    ),
    "WORKER": (
        # Worker count from the client's CPU count, and the per-worker
        # session cache that has to grow with users per worker.
        "CPU_UTILIZATION_FACTOR",
        "MAX_WORKERS_CAP",
        "SESSION_CACHE_MAX_ENTRIES",
        # Health and status reporting cadence.
        "CHECK_INTERVAL",
        "HEALTH_CHECK_INTERVAL",
        "STATUS_SUMMARY_INTERVAL",
    ),
}

# Config fields a submitter sizes for their own client host or server start-up,
# and the correlation header name, free for the same reason as the
# session-affinity settings above.
_FREE_CONFIG_FIELDS = {
    "endpoint": (
        "session_header",
        "wait_for_model_interval",
        "wait_for_model_mode",
        "wait_for_model_timeout",
    ),
    "runtime": (
        "record_processors",
        "record_processors_per_pod",
        "workers",
        "workers_min",
        "workers_per_pod",
    ),
}

_UNHASHED_CONFIG_SECTIONS = (
    "artifacts",
    "gpu_telemetry",
    "logging",
    "mlflow",
    "otel",
    "server_metrics",
    "wandb",
)
_UNHASHED_RUNTIME_FIELDS = (
    "api_host",
    "api_port",
    "communication",
    "dataset_api_base_url",
    "stats_interval",
    "ui",
)

_BUILD_FILE_SUFFIXES = frozenset(
    {".py", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".j2", ".jinja"}
)
_BUILD_INFO_FILENAME = "_build_info.py"

_UNHASHED_KEYS = frozenset({"free", "info", "sha256"})

# Blocks of the hashed document whose own hashes go under info.part_sha256,
# so a mismatch points at the block that differs. "run" is every other
# hashed key.
_HASH_PARTS = {
    "config": ("config",),
    "environment": ("environment",),
    "build": ("aiperf", "plugins"),
}


def build_final_config(run: BenchmarkRun) -> dict[str, Any]:
    """Build the final config document for a resolved run.

    Call it after the resolver chain, so scenario fill-ins are in ``run.cfg``.
    """
    config = run.cfg.model_dump(mode="json")
    free = _take_free_fields(config)
    _drop_unhashed_fields(config)
    environment, free["environment"] = _environment_settings()
    final_config = {
        "canon_version": CANON_VERSION,
        "config": config,
        "random_seed": run.random_seed,
        "single_run": run.sweep_id is None,
        "scenario": _scenario_rules(run.cfg.scenario),
        "environment": environment,
        "plugins": _plugin_packages(),
        "aiperf": dict(_aiperf_build()),
        "free": free,
        "info": {"aiperf_commit": _aiperf_commit(), "cpu_count": os.cpu_count()},
    }
    final_config["info"]["part_sha256"] = part_sha256(final_config)
    return final_config


def canonical_sha256(final_config: dict[str, Any]) -> str:
    """Return the hex sha256 of the hashed part of a final config document."""
    return _sha256(_hashed_items(final_config))


def part_sha256(final_config: dict[str, Any]) -> dict[str, str]:
    """Return the hex sha256 of each block of the hashed document.

    Recorded for triage only: two documents with the same
    :func:`canonical_sha256` have the same part hashes, and the part that
    differs names the block to compare.
    """
    hashed = _hashed_items(final_config)
    parts = {
        name: _sha256({key: hashed[key] for key in keys if key in hashed})
        for name, keys in _HASH_PARTS.items()
    }
    covered = {key for keys in _HASH_PARTS.values() for key in keys}
    parts["run"] = _sha256({k: v for k, v in hashed.items() if k not in covered})
    return parts


def _hashed_items(final_config: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in final_config.items() if k not in _UNHASHED_KEYS}


def _sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(
        orjson.dumps(_integral_floats_as_int(document), option=orjson.OPT_SORT_KEYS)
    ).hexdigest()


def _integral_floats_as_int(value: Any) -> Any:
    """Return ``value`` with every integral float turned into an int.

    Free-form values such as ``endpoint.extra`` keep the YAML literal type, so
    ``temperature: 1`` and ``temperature: 1.0`` would otherwise hash
    differently although the server receives the same number.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _integral_floats_as_int(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_integral_floats_as_int(item) for item in value]
    return value


def write_final_config(final_config: dict[str, Any], path: Path) -> str:
    """Write ``final_config`` with its hash to ``path`` as YAML; return the hash."""
    import yaml

    sha256 = canonical_sha256(final_config)
    text = yaml.safe_dump(
        {"sha256": sha256, **final_config},
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return sha256


def resolve_run_offline(cli_config: CLIConfig) -> BenchmarkRun:
    """Resolve a config the way ``aiperf profile`` does, without running it.

    Follows ``profile`` (``resolve_config`` -> plan -> ``BenchmarkRun``) and
    then runs only the resolvers that read config and local files. Of the
    skipped resolvers, the artifact-dir one only touches ``artifacts.dir``,
    which is not hashed, and the GPU-metrics and comm ones write only to
    ``run.resolved``. The tokenizer one sets ``tokenizer.name`` to ``builtin``
    when it is unset and every model name looks like a placeholder, so this
    function requires ``tokenizer.name``; it also requires a seed. Without
    them a run's hash would depend on the model name or on a fresh random
    seed, and no run could match.

    Raises:
        ValueError: If the config is a sweep or multi-run, or sets no seed or
            no tokenizer name.
    """
    from aiperf.cli_runner import _make_benchmark_run
    from aiperf.config.flags.resolver import resolve_config
    from aiperf.config.loader import build_benchmark_plan
    from aiperf.config.resolution.resolvers import build_config_only_resolver_chain
    from aiperf.orchestrator.orchestrator import resolve_run_seed

    plan = build_benchmark_plan(resolve_config(cli_config, cli_config.config_file))
    if not plan.is_single_run:
        raise ValueError(
            "A submission config must describe exactly one run; remove the "
            "sweep and multi-run settings."
        )
    run = _make_benchmark_run(
        plan.configs[0],
        random_seed=resolve_run_seed(plan, plan.variations[0]),
        variables=plan.variables,
    )
    if run.random_seed is None:
        raise ValueError("randomSeed must be set for a reproducible final-config hash.")
    if run.cfg.tokenizer is None or not run.cfg.tokenizer.name:
        raise ValueError(
            "tokenizer.name must be set for a reproducible final-config hash; "
            "without it the tokenizer follows the served model name."
        )
    build_config_only_resolver_chain().resolve_all(run)
    return run


def _take_free_fields(config: dict[str, Any]) -> dict[str, Any]:
    """Replace free values in ``config`` with the sentinel and return them."""
    endpoint = config["endpoint"]
    endpoint["urls"] = FREE_FIELD_SENTINEL

    model_names = []
    for item in config["models"]["items"]:
        model_names.append(item["name"])
        item["name"] = FREE_FIELD_SENTINEL

    concurrency = {}
    for phase in config["phases"]:
        if phase.get("kind") == "profiling" and phase.get("concurrency") is not None:
            concurrency[phase["name"]] = phase["concurrency"]
            phase["concurrency"] = FREE_FIELD_SENTINEL

    for dataset in config["datasets"]:
        if dataset.get("sha256") is not None and dataset.get("path") is not None:
            dataset["path"] = FREE_FIELD_SENTINEL

    free_sections = {}
    for section, names in _FREE_CONFIG_FIELDS.items():
        values = config[section]
        free_sections[section] = {name: values[name] for name in names}
        values.update(dict.fromkeys(names, FREE_FIELD_SENTINEL))

    headers = endpoint.get("headers") or {}
    credential_headers = sorted(
        name for name in headers if is_credential_header_name(name)
    )
    endpoint["headers"] = {
        name: value
        for name, value in headers.items()
        if not is_credential_header_name(name)
    }

    return {
        "model_names": model_names,
        "concurrency": concurrency,
        "credential_headers": credential_headers,
        **free_sections,
    }


def _drop_unhashed_fields(config: dict[str, Any]) -> None:
    for section in _UNHASHED_CONFIG_SECTIONS:
        config.pop(section, None)
    for field in _UNHASHED_RUNTIME_FIELDS:
        config["runtime"].pop(field, None)
    config["endpoint"].pop("api_key", None)
    config.pop("expected_final_config_sha256", None)


def _scenario_rules(name: str | None) -> dict[str, Any] | None:
    if name is None:
        return None
    from aiperf.common.scenario import get_scenario

    return get_scenario(name).model_dump(mode="json")


def _environment_settings() -> tuple[dict[str, Any], dict[str, Any]]:
    """Split the declared ``AIPERF_*`` settings into hashed and free ones.

    Only declared groups are read. Undeclared keys from a ``.env`` file land
    in the settings' extras, which nothing reads and which may hold secrets.
    """
    hashed: dict[str, Any] = {}
    free: dict[str, Any] = {}
    for group in type(Environment).model_fields:
        settings = getattr(Environment, group).model_dump(mode="json")
        if group in UNHASHED_ENVIRONMENT_GROUPS:
            kept = _HASHED_SETTINGS_IN_UNHASHED_GROUPS.get(group, ())
            settings = {name: settings[name] for name in kept}
            if not settings:
                continue
        free_names = FREE_ENVIRONMENT_SETTINGS.get(group, ())
        if free_names:
            free[group] = {name: settings.pop(name) for name in free_names}
        hashed[group] = settings
    return hashed, free


def _plugin_packages() -> list[dict[str, str]]:
    from aiperf.plugin import plugins

    return [
        {"name": name, "version": plugins.get_package_metadata(name).version}
        for name in sorted(plugins.list_packages())
    ]


@functools.cache
def _aiperf_build() -> dict[str, str]:
    import aiperf

    return {
        "version": aiperf.__version__,
        "files_sha256": package_files_sha256(Path(aiperf.__file__).parent),
    }


def package_files_sha256(package_dir: Path) -> str:
    """Hash a package's code and data files (the plugin registry among them).

    Wheel and editable installs of the same files hash the same: the
    build-time ``_build_info.py`` is skipped, and so are type stubs, docs and
    the web UI's static assets, which do not change what aiperf does.
    """
    files = sorted(
        (path.relative_to(package_dir).as_posix(), path)
        for path in package_dir.rglob("*")
        if path.suffix in _BUILD_FILE_SUFFIXES
        and path.name != _BUILD_INFO_FILENAME
        and "__pycache__" not in path.parts
        and path.is_file()
    )
    digest = hashlib.sha256()
    for relative_path, path in files:
        digest.update(relative_path.encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _aiperf_commit() -> str | None:
    import aiperf

    return None if aiperf.__commit_sha__ == "unknown" else aiperf.__commit_sha__
