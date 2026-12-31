<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AgentPerf v2

AgentPerf v2 measures an inference server under coding-agent load. It replays recorded coding-agent sessions from many
users at once. Each request is sent with its recorded history, tools and pause, and each reply is your server's own.

AIPerf runs the benchmark and measures it. Whether a run counts is decided in
[aa-agentperf](https://github.com/ArtificialAnalysis/aa-agentperf), which is also how you submit a result: see
[Submit a result](#submit-a-result).

## Before you start

You need access to the dataset at https://huggingface.co/datasets/ArtificialAnalysis/agentperf-v2, which is granted on
request. Set `HF_TOKEN` to a token of an account that has it. The dataset has one folder per model: `<model>` below is
the folder of the model your server serves.

Set up the server so that it:

- **Takes every prompt in the dataset.** The context length must be the model's full length (`--max-model-len` on
  vLLM, `--context-length` on SGLang), and the KV cache must have room for one whole prompt and its output cap. Behind
  a router, each engine needs that room on its own. Check both in the server's log before you run.
- **Reasons as the recording did.** Each request carries the recording's reasoning settings and `max_tokens`. If your
  server needs another switch to think, pass it with `--extra-inputs`, for example
  `--extra-inputs '{"chat_template_kwargs": {"thinking": true}}'`. A field the recording sets keeps its value.
- **Reports cached tokens** in its usage figures, for example with `--enable-cache-report` on SGLang.
- **Keeps idle connections open** longer than the pauses between turns. AIPerf reuses a connection idle for up to 300
  seconds; SGLang and vLLM close one after 5 seconds, which fails the next request sent on it. Set
  `SGLANG_TIMEOUT_KEEP_ALIVE=900` or `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900`.
- **Admits more requests than you have users** (`--max-running-requests` on SGLang, `--max-num-seqs` on vLLM). A
  user's subagents run beside its main session, so one user can have several requests in flight.

Behind a router, give AIPerf the router's address as `--url` and every engine's metrics address with
`--server-metrics <address> <address> ...`. Raise the router's time limit for a request above
`--request-timeout-seconds`, and turn off its retries, which hide failed requests.

Start each point you will submit on a freshly started server.

## Run a point

A point is one number of users, `<users>`.

```bash
git clone https://github.com/ArtificialAnalysis/aiperf.git
cd aiperf
git checkout agentperf-v2
uv sync

AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
uv run aiperf profile \
    --scenario agentperf-v2 \
    --public-dataset agentperf_v2 \
    --hf-subset <model>/sets \
    --url localhost:8000 \
    --model <served model name> \
    --endpoint-type chat \
    --tokenizer builtin \
    --use-server-token-count \
    --request-timeout-seconds 7200 \
    --concurrency <users> \
    --benchmark-duration 43200 \
    --failed-request-threshold 0.01 \
    --artifact-dir results/<model>-c<users>
```

- AIPerf reads `<model>/rungs.json` to choose the sessions for your number of users. Any number of users runs.
- AIPerf loads the latest version of the dataset. `--hf-revision <commit>` loads another one.
- `--benchmark-duration` is only a time limit: the run ends on its own. Leave it out and AIPerf stops after 10
  requests.
- `--failed-request-threshold 0.01` cancels the run once more than 1% of its requests have failed.
- `AIPERF_HTTP_TCP_USER_TIMEOUT=900000` gives the server 15 minutes, not 30 seconds, to acknowledge a long prompt
  before AIPerf drops the connection. It applies on Linux.
- From 16 users, also set `AIPERF_LOOP_MEASURE_FOR_SECONDS` to how long to measure. aa-agentperf sets it to the time
  its rules give for the model.
- From 128 users, also set `AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES` to a quarter of the users, so finished sessions
  do not fill the client's memory.

## What a run does

The sessions sit end to end on one timeline, and the users start evenly spaced along it.

1. Every user sends its first request at once. It carries the user's whole history so far, so the server has to read
   all of it. Nothing else is sent until every first request is answered. From 16 users, a first token with content is
   enough for that, as the server has then read the prompt. The rest of a long reply goes on being written. Below 16
   users, the whole reply has to end. A user whose first request fails during this wait, before or after its first
   token, sends its next request in its place.
2. The held requests go out, so the server is slow for a while. Below 16 users, they go out all at once. From 16 users,
   they go out over 60 seconds, each user's at a moment that is the same in every run, and requests that become ready
   meanwhile go out at once. Measuring starts 15 minutes after the wait ended, and every request sent in the next
   `AIPERF_LOOP_MEASURE_FOR_SECONDS` seconds is measured. Then no new requests go out, and those in flight finish and
   count. One for which nothing arrives in the next 15 minutes is given up and recorded as failed. Such a run takes 30 to
   60 minutes longer than it measures, or more when a long reply is still streaming, up to `--benchmark-duration`.
3. Below 16 users, measuring starts at once. Each user is measured over its own stretch, from its place on the timeline
   to the next user's, which can take hours. A user that finishes keeps replaying, so the load does not drop. What it
   sends after that counts in the speed and the throughput, as everything in flight does, and not in the latency
   figures.

The run stops early, still writes its results, and exits with an error if:

- the first request of some user is still not answered, as in step 1, 30 minutes into the run
  (`AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS` changes the limit),
- while measuring, a request of any user or subagent waits more than 15 minutes for its first token
  (`AIPERF_LOOP_FIRST_TOKEN_WAIT_CAP_SECONDS` changes the limit). Only the part of the wait inside measuring counts, and
  a pause in the middle of a reply does not, or
- the server refuses a prompt as too long for its context.

With `--failed-request-threshold`, the run is also cancelled once more requests have failed than it allows. It still
writes its results, which say `was_cancelled: true`.

## Read the results

The AgentPerf figures are in `profile_export_aiperf.json` in `--artifact-dir`. The console does not print them.

| Field | What it is |
| --- | --- |
| `pooled_speed.slice_requests.tokens_per_second` | The speed each user gets: output tokens divided by the total time spent waiting for them, from sending each request to the end of its reply. Both count only what falls inside the measuring window, from every request in flight in it. A reply's tokens are spread evenly from its first token to its end. `pooled_speed.agents` gives each user's own count. |
| `window_throughput.tokens_per_second` | The server's throughput: input and output tokens per second over the measuring window, cached input included, from every request, measured or not. |

The same file says how the run went:

- `run_stop` is why the run stopped early. It is absent when the run ended on its own.
- `loop_run.window.ended_by` is what ended measuring: `time` (the measuring time), `slices` (every user finished), `stop`
  (see `run_stop`) or `run_limit` (`--benchmark-duration`, or the run was cancelled). Do not compare a `run_limit` run
  with a finished one.
- `is_complete` is false when AIPerf could not finish its own summary, for example because it ran out of time
  (`AIPERF_RECORD_PROCESS_RECORDS_TIMEOUT`). `incomplete_reason` says why. The latency and token figures are then
  missing, and the AgentPerf figures are there, as they come from `profile_export.jsonl`.
- `loop_run.requests` is how many requests were sent, without cancelled ones. `profile_export.jsonl` has one line for
  each that came back. Fewer lines mean that a request was lost.
- `measuring_start_s` is the time from the first request to the start of measuring.
- `loop_run.first_replies_ns` is when every user's first request was answered, as in step 1: from 16 users, when the
  last of them gave its first token. The 15-minute wait counts from it.
- `metadata.dataset.hf_revision` is the dataset version the run replayed.
- `metadata.submission_valid` is not the AgentPerf verdict.

The latency and token figures AIPerf prints count measured requests only, each one whole. `profile_export.jsonl` has one line per
request: measured requests carry `slice_lane`, and the rest carry `outside_slice: true`.
[Working with profile exports](working-with-profile-exports.md) describes each field.

## Submit a result

Only a run made through [aa-agentperf](https://github.com/ArtificialAnalysis/aa-agentperf) can be published. It holds
the rules (which dataset version and settings count, the checks and their limits) and gives the verdict. It starts
AIPerf itself, so you do not run the command above for a submission. Its README says how to submit a point.

`agentperf grade` also reads a run made with AIPerf alone and shows its figures and checks, but that run cannot be
published.
