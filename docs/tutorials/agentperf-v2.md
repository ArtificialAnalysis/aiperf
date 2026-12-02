<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AgentPerf v2

AgentPerf v2 measures an inference server under coding-agent load, by replaying recorded coding-agent sessions from many
users at once. Every request is sent with its recorded history, its recorded tools and its recorded pause, and each reply
is the server's own.

## Quick start

You need an OpenAI-compatible server and access to the dataset on Hugging Face, which is granted on request at
https://huggingface.co/datasets/ArtificialAnalysis/agentperf-v2. Set `HF_TOKEN` to a token of the account that has access.

```bash
git clone https://github.com/ArtificialAnalysis/aiperf.git
cd aiperf
git checkout agentperf-v2
uv sync

uv run aiperf profile \
    --scenario agentperf-v2 \
    --public-dataset agentperf_v2 \
    --hf-subset glm-5.3-flash/public \
    --url localhost:8000 \
    --model <served model name> \
    --endpoint-type chat \
    --tokenizer builtin \
    --use-server-token-count \
    --request-timeout-seconds 3600 \
    --concurrency 128
```

`--hf-subset` picks the recordings: `<model>/public`, where model is `deepseek-v4.1-flash`, `glm-5.3-flash` or `kimi-k3`.
`--concurrency` is the number of users. `--benchmark-duration` is a time limit, not the length of the run, and defaults
to 12 hours.

This command is for trying the benchmark. Its result reports `final_config_unverified`, because a submission runs the
config published for its model, see [Submission config and final-config hash](#submission-config-and-final-config-hash).

At high concurrency, cap aiperf's session cache so finished sessions cannot use up the client's memory: set
`AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES` to about 8 × users ÷ workers. The default was fine at 16 users. Do not set it
below users ÷ workers: a session evicted while it is still running loses the responses in its history. This setting
does not change the [final-config hash](#submission-config-and-final-config-hash).

Use the recordings of the model your server is serving. Your server must report cached tokens in its usage figures for the
cache results to appear: for example, `--enable-cache-report` on SGLang.

## What a run does

The dataset's sessions sit end to end on one timeline, which is the loop. `N` users are spaced evenly along it, and each
replays the stretch up to the next user. Together they replay every request once.

| Stage | What happens | Measured |
| --- | --- | --- |
| Priming | Each user sends its history as one request with `max_tokens: 1`, over 5 minutes. Subagents running at that moment are primed too. | No |
| Burn-in | Each user replays the 15 minutes of the loop before its slice, so the server's cache fills as it would on a running system. | No |
| Slice | Each user replays its slice. | Yes |
| Overrun | A user that finishes early keeps replaying, so load stays at `N` until the last slice is done. | No |

The run stops when every user has finished its slice.

Short loops serve low concurrency. A run uses the longest of the first 16, 32 and 64 hours of the loop, or the whole loop,
that gives each user at most 75 minutes, and the 16-hour set if none does. Each set matches the whole dataset closely.
Below the concurrency at which a set fits, a slice is longer than 75 minutes of recorded time. How long it takes on the
clock depends on the server: recorded idle time is replayed as is, and each request takes as long as the server needs.

## Reading the results

- Latency and token figures count slice requests only.
- Rates, such as output tokens per second, divide by the average length of one slice, because slices overlap without lining
  up exactly.
- `profile_export.jsonl` keeps every request. Requests with `outside_slice: true` were sent for load and are not in the
  results. Slice requests carry `slice_lane`.

If the run reaches its time limit first, the log says how many slices were unfinished, and
`profile_export_aiperf.json` records the count as `metadata.unfinished_slices`. Those results do not cover the whole
loop, so do not compare them with a finished run; under a submission config such a run is not a valid submission
(`slices_unfinished`, see below). When burn-in and one slice span more recorded time than the benchmark duration,
aiperf warns at the start: the run finishes only if the server is faster than the recording.

`metadata.finish_reason_counts` counts the measured requests by the `finish_reason` the server reported, for example
`{"stop": 950, "tool_calls": 412, "length": 3}`. Each record in `profile_export.jsonl` carries its own
`finish_reason`. aiperf only records it; nothing is judged on it. A `length` count shows that a server-side output cap
cut responses short. Only the OpenAI chat and completions endpoints read `finish_reason`; other endpoint types leave it
null. A streamed final chunk that carries only `finish_reason` now appears as one extra content-less response in the
parsed responses of the raw export; timing metrics skip it.

## Dataset format

The dataset is `dag_jsonl` with one addition: each turn has a `timestamp`, in milliseconds, on the loop's timeline. This is
how far along the loop the turn sits, assuming a fixed server speed, so that users can be spaced evenly by time.

To run your own file, use `--input-file <file> --custom-dataset-type dag_jsonl` in place of `--public-dataset` and
`--hf-subset`, and set `--benchmark-duration` yourself, or the run stops after one pass of the sessions. Every turn needs a
`timestamp`.

## Submission config and final-config hash

A submission uses the config file published for its model, `docs/tutorials/agentperf-v2/<model>.submission.yaml`.
Only the endpoint URL, the served model name and the number of users come from the command line:

```bash
uv run aiperf profile \
    --config <model>.submission.yaml \
    --url localhost:8000 \
    --model <served model name> \
    --concurrency 128
```

Before the run starts, aiperf resolves the config the same way it always does, including the scenario's fill-ins, and
writes the result to `final_config.yaml` in the artifact directory. The file holds:

| Key | Contents |
| --- | --- |
| `config` | The whole resolved benchmark config, with every default, except the sections listed below. |
| `random_seed` | The run seed. |
| `single_run` | False for every run of a sweep or of `--num-profile-runs`, so none of them matches a reference hash. |
| `scenario` | The scenario's rules, including its loop settings. |
| `environment` | Every declared `AIPERF_*` setting, except groups that only affect logging, display, service plumbing, exporters or Kubernetes. Other keys in a `.env` file are not read. |
| `plugins`, `aiperf` | The installed plugin packages, the aiperf version and a hash of the aiperf package's code and data files. A wheel and a source checkout of the same commit hash the same. |
| `free` | The values of the free fields listed below, and the names of credential headers. |
| `info` | The aiperf commit, when the install records it, the client's CPU count, and `part_sha256`: the same hash taken over `config`, `environment`, `build` (`aiperf` and `plugins`) and `run` (every other hashed key) on their own, so a mismatch points at the block that differs. |
| `sha256` | The hash of everything above except `free` and `info`. |

The free fields do not change the hash. Config fields are replaced by `<free>` and their values kept under `free`,
except the endpoint URLs and a file dataset's path, which are only replaced. Free `AIPERF_*` settings are left out of
`environment` and kept under `free.environment`. The free fields are:

- the endpoint URLs, the model names, the profiling concurrency, and the path of a file dataset whose `sha256` is pinned;
- the client sizing fields `runtime.workers`, `runtime.workers_min`, `runtime.workers_per_pod`,
  `runtime.record_processors` and `runtime.record_processors_per_pod` (`--workers-max`, `--record-processors`), and the
  server start-up wait `endpoint.waitForModel*` (`--wait-for-model-*`);
- the correlation header name `endpoint.sessionHeader` (`--session-header`), and the `AIPERF_*` session-affinity
  headers (`AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID`, `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID`,
  `AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID`, `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID`). These do
  add or rename request headers. They are free by policy, because the header a server router reads depends on the
  serving stack, so which ones to send is the submitter's choice. Each copies the session's correlation id, which every
  request already carries; the Dynamo toggle also sends `X-Dynamo-Parent-Session-ID`, the parent session of a subagent,
  which the dataset's trajectories already define;
- `AIPERF_*` settings that only size the client, reach the endpoint, pick local paths, bound setup-time downloads or set
  reporting intervals: worker and record-processor sizing (`AIPERF_WORKER_MAX_WORKERS_CAP`,
  `AIPERF_WORKER_CPU_UTILIZATION_FACTOR`, `AIPERF_RECORD_PROCESSOR_SCALE_FACTOR`,
  `AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES`), HTTP connectivity (proxy, TLS verification, IP family, socket buffers,
  TCP keepalive probes), the dataset mmap paths and cache, dataset and tokenizer download timeouts and retries, and the
  export flush, checkpoint, health-check and status intervals. The full list is `FREE_ENVIRONMENT_SETTINGS` in
  `src/aiperf/config/final_config.py`. Settings that decide how often a request has to reconnect or resolve DNS stay
  hashed, because that time falls inside measured latency: `AIPERF_HTTP_FORCE_CLOSE`, `AIPERF_HTTP_KEEPALIVE_TIMEOUT`,
  `AIPERF_HTTP_USE_DNS_CACHE` and `AIPERF_HTTP_TTL_DNS_CACHE`. `AIPERF_HTTP_CONNECTION_LIMIT` stays hashed too; it caps
  open connections per worker, so the client-wide cap is that limit times the worker count. Any setting added later
  stays hashed until it is listed there.

Settings that only
decide where results go or how they are shown are left out: the artifact directory and export settings, GPU telemetry,
server metrics, MLflow, Weights & Biases, OpenTelemetry, logging, the UI, the stats interval and the IPC path. So are
the API key and the well-known credential headers such as `Authorization` and `X-Api-Key`. A header whose name contains
a credential word such as `auth`, `token`, `secret` or `password` counts by name only, because its value is redacted;
any other header counts with its value. Everything else counts: an extra request field such as `temperature`, a different endpoint type
or request timeout, an idle-gap cap, an `AIPERF_*` setting such as `AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS`, the
dataset revision and sha256, the tokenizer and its revision, the scenario, and the aiperf build.

The hash is the sha256 of the JSON encoding of that document, with sorted keys and no whitespace. It is also written to
`profile_export_aiperf.json` as `metadata.final_config_sha256`, next to `metadata.final_config_canon_version`.

To get the reference hash without running a benchmark, resolve the same file:

```bash
uv run aiperf config hash <model>.submission.yaml
```

The published config carries that reference hash as `benchmark.expectedFinalConfigSha256`; the field itself is not part
of the hash. The run is never stopped or changed by it. At the end, aiperf compares the two hashes and records the result
in `profile_export_aiperf.json`:

| Field | Meaning |
| --- | --- |
| `metadata.final_config_expected_sha256` | The hash from `expectedFinalConfigSha256`, or null. |
| `metadata.final_config_match` | True when the run's hash equals it, false when it differs, null when the config has none. |
| `metadata.submission_valid` | Under the `agentperf-v2` scenario, false when a check below fails, with its reasons in `metadata.submission_invalid_reasons`. |

Under `agentperf-v2`, no check stops a run: every config may be changed, every run goes end to end, and the checks only
decide whether the result is a valid submission. The exceptions are runs that cannot work at all: no trace dataset (the
synthetic default), dataset bytes that do not match their pinned `sha256`, or a pin on a dataset that cannot check it.
A run is a valid submission only when all of these hold:

| Reason when it fails | Check |
| --- | --- |
| `final_config_mismatch`, `final_config_unverified` | `final_config_match` is true. |
| `context_overflow_rate_exceeded` | Context overflows are at most `AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT` (1%) of responses. |
| `error_rate_exceeded` | Other error responses are at most `AIPERF_AGENTX_ERROR_RATE_LIMIT` (0.1%) of responses. |
| `slices_unfinished` | At most `AIPERF_AGENTX_UNFINISHED_SLICES_LIMIT` (0) slices are unfinished when the run ends. |
| `run_cancelled` | The run was not cancelled. |
| `scenario_rules_violated` | The config follows the scenario's rules: agentic-replay timing, streaming on, the agentperf_v2 or `dag_jsonl` loader, recorded trace delays kept, no input truncation and the cache-bust setting. |

The three limits are part of the hash, so a run that changes one does not match. Their defaults are placeholders;
the right values for agentperf-v2 are still to be decided. The error-rate and slice limits apply only to scenarios
that check runs against a submission config.

Everything else that could make a server look faster is closed by the published config itself rather than by a rule in
aiperf. The config pins each such value, for example no output-length field (`max_tokens`, `stop`, `ignore_eos`,
`osl`), every sampling value the request can carry, the chat endpoint, no idle-gap or inter-turn delay cap, the dataset commit and sha256, and the duration. Any
change to one of them, a sweep or `--num-profile-runs` included, shows up as `final_config_mismatch`. Tightening or
loosening one later is an edit to the published config and its hash, not to aiperf.

The console summary ends with a "Submission check" panel that shows the same verdict and both hashes. When they differ,
compare the run's `final_config.yaml` with `aiperf config hash <published config> -o reference.yaml` to see which
fields changed. A run of a sweep or of `--num-profile-runs` is never a submission, so the aggregate export of such runs
reports `final_config_mismatch`, or `final_config_unverified` when the config has no expected hash (and
`scenario_with_sweep` for a sweep).

A results checker should compare against its own copy of the reference hash, not the `expectedFinalConfigSha256` in the
submitted config, which a submitter can edit.

The published config pins the dataset and tokenizer:

- `dataset.revision` is the Hugging Face commit of the dataset, and `dataset.sha256` is the sha256 of the subset file. The
  file is downloaded at that revision and the run fails if its bytes do not match. A file dataset can pin its file the
  same way with `sha256`.
- `tokenizer.name` and `tokenizer.revision` name the tokenizer. Without `tokenizer.name`, the tokenizer would follow the
  served model name, which is free.
- `randomSeed` is set, because a run without one picks a fresh seed and never matches.

`aiperf config hash` refuses a config without `randomSeed` or `tokenizer.name`, or one that describes a sweep or several
runs. It warns on stderr, without failing, when the dataset is not pinned.

Only local `aiperf profile` runs write `final_config.yaml`; runs started through the Kubernetes operator do not record a hash.

Two things stay outside the hash. `AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES` is free, because at high concurrency it has
to be lowered to cap the client's memory; set below users ÷ workers, it evicts sessions that are still running, and
their next turns are sent without the earlier replies. aiperf logs a warning when the cache starts evicting, but the
run is not flagged. And settings that live on the server, such as default sampling values, the chat template, the
maximum model length or speculative decoding, are outside what the client can check.
