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

This runs one point, 16 users against a server of Kimi K3.1 Pro:

```bash
git clone https://github.com/ArtificialAnalysis/aiperf.git
cd aiperf
git checkout agentperf-v2
uv sync

model=kimi-k3.1-pro
users=16

uv run hf download ArtificialAnalysis/agentperf-v2 $model/rungs.json --repo-type dataset --local-dir data
hours=$(uv run python -c "import json, sys; print(next(r['hours'] for r in json.load(open(sys.argv[1]))['rungs'] if int(sys.argv[2]) in r['points']))" data/$model/rungs.json $users)
longest=$(uv run python -c "import math, sys; print(math.ceil(float(sys.argv[1]) * 3600 / int(sys.argv[2])) + 1)" $hours $users)

AIPERF_LOOP_SET_HOURS=$hours AIPERF_LOOP_LONGEST_PASS_SECONDS=$longest \
AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
uv run aiperf profile \
    --scenario agentperf-v2-free-replay \
    --public-dataset agentperf_v2 \
    --hf-subset $model/sets \
    --url localhost:8000 \
    --model <served model name> \
    --endpoint-type chat \
    --tokenizer builtin \
    --use-server-token-count \
    --request-timeout-seconds 3600 \
    --concurrency $users \
    --benchmark-duration 7200 \
    --artifact-dir results/$model-c$users
```

## The dataset

The dataset has one folder per model: `deepseek-v4.1-flash-1017`, `kimi-k3.1-pro` and `ergo`, with `minimax-m4` to
follow. Use the recordings of the model your server is serving. Each folder holds three files:

| File | What it holds |
| --- | --- |
| `sets.dag.jsonl` | The file runs replay: the model's sessions, ordered as nested rungs. |
| `rungs.json` | The rungs. Each has `points`, the user counts that replay it, and `hours`, its length on the loop. |
| `public.dag.jsonl` | Every published session for the model, which the rungs are drawn from. Runs do not need it. |

`--public-dataset agentperf_v2 --hf-subset <model>/sets` downloads `<model>/sets.dag.jsonl` into the Hugging Face cache.
`uv run hf download ArtificialAnalysis/agentperf-v2 <file> --repo-type dataset --local-dir data` fetches any file.

## Running a point

A point is one number of users, `N`. It must be one of the `points` in `rungs.json`: 1, 4, 8, 16, 32, 64, 128, 256, 512
or 1024. For each point:

1. Find the rung whose `points` contains `N`, and take its `hours`.
2. Set `AIPERF_LOOP_SET_HOURS` to those hours. This makes the rung the loop.
3. Set `AIPERF_LOOP_LONGEST_PASS_SECONDS` to `ceil(hours × 3600 ÷ N) + 1`, one user's share of the rung in seconds, plus
   one. No longer stretch of the file fits it, so the run replays the rung and no more.
4. Run `aiperf profile` as in the quick start, with `--concurrency N`. Below 16 users, pass `--benchmark-duration 43200`
   in place of 7200.

For Kimi K3.1 Pro at 16 users, the rung is 21.339 hours, so `AIPERF_LOOP_LONGEST_PASS_SECONDS` is 4803. Without these
two settings, a run uses the scenario's own loop rules, which these datasets were not tested with.

The other settings:

- `--benchmark-duration 7200` stops the run after 2 hours at most. It is a time limit, not the length of the run. Below
  16 users, pass `--benchmark-duration 43200`, 12 hours, in its place: a run that replays the whole rung can take more
  than 2 hours. Do not leave the flag out: without it, aiperf stops the run after 10 requests.
- On Linux, aiperf drops a connection when the server has not acknowledged data it sent within 30 seconds.
  `AIPERF_HTTP_TCP_USER_TIMEOUT=900000` raises that to 15 minutes, as prompts reach about a million tokens.
- At high concurrency, cap aiperf's session cache so finished sessions cannot use up the client's memory: set
  `AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES` to about 8 × users ÷ workers. The default was fine at 16 users.

Each request carries the recording's reasoning settings and a `max_tokens` of at most 32,768. Your server must reason as
the recording did, or replies come out much shorter: if it needs another switch to think, pass it with `--extra-inputs`,
for example `--extra-inputs '{"chat_template_kwargs": {"thinking": true}}'`. A field the recording also sets keeps the
recording's value. Your server must also report cached tokens in its usage figures for the cache results to appear: for
example, `--enable-cache-report` on SGLang.

## Free and fixed replay

A run replays in one of two modes, set by `--scenario`:

| Scenario | Reply length | Endpoint type |
| --- | --- | --- |
| `agentperf-v2-free-replay` | The model stops where it would, up to the recording's `max_tokens`. | `chat` |
| `agentperf-v2-fixed-replay` | Each reply runs to the length of the recorded reply, held to the turn's `max_tokens`: that length becomes its `max_tokens`, and `ignore_eos` is on. | `chat`, or `rendered_chat` on SGLang |

`agentperf-v2` is another name for `agentperf-v2-free-replay`. `metadata.scenario` in `profile_export_aiperf.json` names
the mode, so results from the two modes are not compared.

Free replay refuses `ignore_eos` and `min_tokens` in `--extra-inputs`. Fixed replay needs a dataset that records reply
lengths, as `output_tokens`, and refuses a file with none. A turn without one recorded an empty reply and replays a
one-token reply. Fixed replay checks every reply's length: the first reply of another length ends the run with an
error.

SGLang's chat endpoint ends a reply at a tool call even with `ignore_eos`. With `--endpoint-type rendered_chat`, aiperf
sends each request to the server's `/v1/tokenize`, which renders it with the server's own chat template, then sends the
token ids to `/v1/completions`, which has no tool-call handling. A request's time, and so its time to first token, runs
from the tokenize call, as a chat request's time includes the server rendering it. A router in front of the server must
pass both paths through.

In fixed replay every reply reaches `max_tokens`, so the run checks on such replies are unavailable.

## What a run does

The sessions of the rung for `N` users sit end to end on one timeline, which is the loop. The users are spaced evenly
along it, and each replays the stretch up to the next user, which is its slice.

| Stage | What happens | Measured |
| --- | --- | --- |
| Start | Every user sends the first request of its slice at once. It carries the user's whole history, so the server has to read it all. Nothing else goes out until every first request has come back. | No |
| Slice | Each user replays its slice. | Yes, while measuring |
| Overrun | A user that finishes its slice keeps replaying, so load stays at `N` until the run stops. | No |

Measuring starts when every user's first request has come back, and the requests held until then go out. From 16 users,
measuring stops 60 minutes later, or sooner if every user has finished its slice. No new requests go out after that, and
the requests in flight finish and count. If a slice is longer than the measuring time, only its first part is measured.
Below 16 users there is no 60-minute stop: every user replays its whole slice, so the run measures the whole rung. If
some user's first request has still not come back 30 minutes into the run, the run ends as failed;
`AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS` raises that limit.

From 16 users, a run lasts up to about 90 minutes: the first requests, 60 minutes of measuring, then the last replies.
Below 16 users, a run lasts as long as its slices take, which can be hours.

Fewer users replay a shorter loop. `sets.dag.jsonl` starts with the shortest rung's sessions, and each longer rung adds
sessions to the one before. The longest rung holds every session, and for some models a second copy of each, whose first
prompt starts with a line naming the copy so no cache serves one copy from the other. Each rung matches all of the model's
published sessions closely; `gaps` in `rungs.json` gives the differences.

## Reading the results

- Latency and token figures count measured requests only.
- Rates, such as output tokens per second, divide by the average wall time over which a user was measured, because slices
  overlap without lining up exactly. For a user that finished its slice, that is the time from its first measured request
  to its last reply, plus the parts of the pauses at either end that lie inside the slice (pauses replay in real time),
  plus any idle time skipped in between. The scenario skips any time when no request is in flight or ready. For a user
  still in its slice when measuring stopped, it is the time from the start of measuring to the stop, or to its last reply
  if that came later.
- `profile_export.jsonl` keeps every request. Requests with `outside_slice: true` were sent for load, or before measuring
  started, and are not in the results. Measured requests carry `slice_lane`.

The log shows how a run ended. `Loop: measured for 3600 s` means measuring stopped at 60 minutes; the warning
`Loop: stopped with ... slices unfinished` that follows it is expected. `Loop: lane ... passed its slice, 0 left` means
every user finished its slice first. Below 16 users, only the second should appear. If neither appears, the run reached
`--benchmark-duration` first: its results do not cover the whole measuring time, so do not compare them with a
finished run.

## Run checks

At the end of a run, aiperf grades it with the checks below and prints them in a `Run Checks` table. Each check is ok,
warn, fail, or unavailable when the run lacks the data it needs. A failed check makes the run an invalid submission:
`profile_export_aiperf.json` still holds every result, with `metadata.submission_valid` set to false and one
`run_check_failed:<check>` entry in `metadata.submission_invalid_reasons` per failed check. The checks themselves are under
`run_checks` in the same file. A failed check does not change aiperf's exit code.

| Check | What it measures | Warn | Fail |
| --- | --- | --- | --- |
| `output_vs_recorded` | Output tokens against the recorded reply lengths, summed over the measured replies. Single replies vary widely, so only the run total is judged. | beyond ±15% | beyond ±30% |
| `replies_at_cap` | Share of measured replies that reached `max_tokens`. | > 0.5% | > 2% |
| `output_in_capped_replies` | Share of output tokens in replies that reached `max_tokens`. | > 5% | > 10% |
| `looping_replies` | Share of measured replies that reached `max_tokens` and whose text zlib shrinks by more than 80%, which marks a loop. | any | > 0.5% |
| `throughput_collapse` | 5-minute bins of output throughput, counting every request in flight, under half the median bin. | 1 bin | 3 or more bins |
| `time_after_last_content` | Share of measured request time after the last chunk with content. | > 2% | > 10% |
| `prompt_vs_recorded` | The server's prompt token count against the recording's, summed over the measured requests. | beyond ±3% | beyond ±10% |
| `failed_requests` | Share of requests that failed or overflowed the context, measured or not. Requests cut off by the run's own stop do not count. | > 0.5% | > 1% |
| `acceptance_length` | Speculative-decoding acceptance length, from SGLang, vLLM or TensorRT-LLM metrics, or vLLM's per-request stats. | missing | – |

`output_vs_recorded` and `prompt_vs_recorded` need the recorded token counts on each turn (see below).

## Dataset format

The dataset is `dag_jsonl` with these additions on each turn:

- `timestamp`, in milliseconds, on the loop's timeline. This is how far along the loop the turn sits, assuming a fixed
  server speed, so that users can be spaced evenly by time.
- `output_tokens` and `input_tokens`, optional: the completion and prompt tokens of the recorded request, as the recording
  server counted them. They are not sent; the run checks compare the server's counts with them, and fixed replay
  sends `output_tokens` as the turn's `max_tokens`.

To run your own file, use `--input-file <file> --custom-dataset-type dag_jsonl` in place of `--public-dataset` and
`--hf-subset`, and set `--benchmark-duration` yourself, or the run stops after one pass of the sessions. Every turn needs a
`timestamp`.
