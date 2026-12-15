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
aiperf runs on Python 3.11, 3.12 or 3.13; `uv sync` picks one of them.

Before a long run, check your server against [Running a point](#running-a-point): the cap and the prompt size it
must accept, the token counts it must report, and any switch it needs to reason as the recording did. The quick
start below is for Kimi; for DeepSeek on SGLang, pass the `--extra-inputs` given there.

This runs one point, 16 users against a server of Kimi K3.1 Pro. Set `url` to your server's address, and `served` to
the name your server gives the model:

```bash
git clone https://github.com/ArtificialAnalysis/aiperf.git
cd aiperf
git checkout agentperf-v2
uv sync

model=kimi-k3.1-pro    # the model's folder in the dataset
users=16
url=localhost:8000
served=kimi-k3.1-pro   # the name your server gives the model

AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
uv run aiperf profile \
    --scenario agentperf-v2 \
    --public-dataset agentperf_v2 \
    --hf-subset $model/sets \
    --url $url \
    --model $served \
    --endpoint-type chat \
    --tokenizer builtin \
    --use-server-token-count \
    --request-timeout-seconds 7200 \
    --concurrency $users \
    --benchmark-duration 10800 \
    --artifact-dir results/$model-c$users
```

The run writes its files to `results/$model-c$users/`:

| File | What it holds |
| --- | --- |
| `profile_export_aiperf.json` | The results and the verdict. |
| `profile_export.jsonl` | One row per request. |
| `logs/aiperf.log` | The log. The `Loop:` lines quoted on this page are here. They are on the screen too only when aiperf shows no dashboard, as in a batch job or with its output sent to a file. |
| `inputs.json` | Every request body as built from the dataset: about 580 MB for DeepSeek. The run's own mark at the head of each conversation is added as a request is sent, so it is not in this file. |
| `gpu_telemetry_export.jsonl` | Readings of every GPU the machine's exporter reports, when it has one. With another server on the same machine, that server's GPUs are in it too: nothing in the file says which GPUs served the run, so say which when you give a power figure. A reading is only as fresh as the exporter makes it: one that renews its values every 30 seconds, as on one of the systems here, cannot show a stall of 10. |

While it runs, aiperf also keeps a copy of the dataset in the system's temporary folder, of about the same size.

To stop a run, press Ctrl-C once, or send the client one interrupt signal. It cancels the requests in flight and writes
its results, as an invalid submission with `run_cancelled`, even when no request was measured yet. It exits with code
0 after an interrupt, or with 1 when every request that had ended by then had failed, so read `submission_valid`,
not the exit code. A second interrupt, more than a second after the
first, kills the run before anything is written.

## The dataset

The dataset has one folder per model: `deepseek-v4.1-flash-1017`, `kimi-k3.1-pro`, `ergo` and `minimax-m4`. The
client has no settings file for `minimax-m4` yet, so a run of it is not a valid submission. Use the recordings of the
model your server is serving. The repository's other folders hold only a `public.dag.jsonl` and cannot be run. Each
of the four folders holds three files:

| File | What it holds |
| --- | --- |
| `sets.dag.jsonl` | The file runs replay: the model's sessions, ordered as nested rungs. |
| `rungs.json` | The rungs. Each has `points`, the user counts that replay it, and `hours`, its length on the loop. |
| `public.dag.jsonl` | Every published session for the model, which the rungs are drawn from. Runs do not need it. |

`--public-dataset agentperf_v2 --hf-subset <model>/sets` downloads `<model>/sets.dag.jsonl`, `<model>/rungs.json` and the
dataset's `manifest.json` into the Hugging Face cache. The scenario refuses another subset, such as `<model>/public`: it
has no rung, so its loop would not be the one every other run replays.

aiperf checks each file it reads against `manifest.json`, which gives every file's SHA-256 and size, and the manifest
against a hash aiperf holds. A file that differs, such as one edited in the cache, is refused, and the message gives the
command that downloads it again.

aiperf replays one version of the dataset: commit `462a8ffbe2ea37475d03d40774e1b32b6cf364a6` of the repository. The
run checks' levels were set on that version, and results from two versions do not compare, so a newer version of the
dataset comes with a newer aiperf. `metadata.dataset.hf_revision` in the results names it.

To run on a machine with no network access, fill the cache first, on a machine that has it, with that version:
`uv run hf download ArtificialAnalysis/agentperf-v2 <model>/sets.dag.jsonl <model>/rungs.json manifest.json
--repo-type dataset --revision 462a8ffbe2ea37475d03d40774e1b32b6cf364a6`.
With `--local-dir`, the same command fetches a file to read, and does not fill the cache.

## Running a point

A point is one number of users, `N`, from 1 to 1024. Run `aiperf profile` as in the quick start, with
`--concurrency N`. Below 16 users, pass `--benchmark-duration 43200` in place of 10800.

aiperf reads `rungs.json` itself. Its `points` are 1, 4, 8, 16, 32, 64, 128, 256, 512 and 1024, and aiperf replays the
rung whose `points` contains `N`. For an `N` between two points it replays the rung of the next point up: 2 users
replay the rung of 4, and 300 users the rung of 512. That rung was sized for more users, so each user's slice is longer
than at the point itself, never shorter. aiperf refuses an `N` above the largest point. For Kimi K3.1 Pro at 16 users,
the rung is 21.339 hours. The point whose rung was replayed, and the rung's hours and request count, are
in `metadata.dataset` of `profile_export_aiperf.json`, as `rung_point`, `rung_hours` and `rung_requests`.

Earlier versions of this page set `AIPERF_LOOP_SET_HOURS` and `AIPERF_LOOP_LONGEST_PASS_SECONDS` by hand. Leave them
out: a value that differs from the dataset's rung is refused. They still set the loop for a file of your own, which has
no `rungs.json`.

The other settings:

- `--benchmark-duration 10800` stops the run after 3 hours at most. It is a time limit, not the length of the run: it
  leaves room for the start, the 10 minutes before measuring, the 60 minutes of measuring, and the replies still coming when measuring stops. Below 16
  users, pass `--benchmark-duration 43200`, 12 hours, in its place: a run that replays the whole rung can take more
  than 3 hours. Without the flag, the limit is 12 hours.
- `--request-timeout-seconds 7200` fails a request that has run for 2 hours. That is longer than the 60 minutes of
  measuring on purpose: a request sent as measuring begins and still running when it stops is left to finish, and
  counts. With 3,600, such a request fails as a timeout at that moment. Without the flag, the limit is 6 hours.
- On Linux, aiperf drops a connection when the server has not acknowledged data it sent within 30 seconds.
  `AIPERF_HTTP_TCP_USER_TIMEOUT=900000` raises that to 15 minutes, as prompts reach about a million tokens.
- From 128 users, cap aiperf's session cache so finished sessions cannot use up the client's memory: set
  `AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES` to about 8 × users ÷ workers. aiperf starts one worker for each user, up
  to 32, or fewer on a machine with few cores, so from 32 users that is users ÷ 4. The default was fine up to 64
  users. With the cap set, aiperf may warn that sessions "may lose their history". The published datasets carry each
  turn's whole prompt, so nothing is lost: two operators compared every prompt sent with the recording.
- Run aiperf on the server's machine or next to it. The wait for a first token counts in pooled speed, so a slow link
  lowers the result.
- With DeepSeek's dataset the client needed about 15 GB of memory at 16 users and 27 to 37 GB from 32 users up
  (the sum over its processes); with Kimi's, whose prompts are over twice as large as text, 31 GB at 16 users and
  58 GB at 64. It needed one to three processor cores. On disk, a run writes `inputs.json` (585 MB for DeepSeek,
  1,335 MB for Kimi), the per-request file, and a copy of the dataset in the temporary folder while it runs.
- Start a point you will submit on a freshly started server. aiperf marks each run's prompts with the run's own id,
  so a run does not find an earlier run's prompts in the server's cache, and between trial runs that is enough:
  you need not restart the server or clear its cache. A server keeps more than its prompt cache from one run to the
  next, so a submitted point does not follow another run on the same server.

aiperf sends the model's sampling settings on every request: the `temperature` and `top_p` its sessions were recorded
with, and neutral values for `top_k`, `min_p` and the three penalties, so that no server default applies. They are in
`src/aiperf/common/scenario/agentperf_v2_models/<model>.json`, and your server must not override them. An
`--extra-inputs` value that differs from one of them is refused; `--unsafe-override` lets it through and marks the run
as not a valid submission. A model with no settings file, or a file of your own, runs without them, with
`model_settings_missing` in `metadata.submission_invalid_reasons`.

Servers write "no top-k limit" differently: SGLang takes `top_k` -1 and refuses 0, TensorRT-LLM takes 0 and refuses -1,
and vLLM takes either. aiperf sends -1. On TensorRT-LLM, pass `--extra-inputs top_k:0`: the settings file lists it
under `sampling_also_accepted`, so the run stays a valid submission. Through Dynamo the -1 needs no change: Dynamo
turns it into 0 for the engine.

`--extra-inputs` may hold only `chat_template_kwargs`, for a server that needs a switch to reason as the recording
did, and the sampling fields above: with the pinned values, or by hand for a model that has no settings file yet.
The model's settings file lists the `chat_template_kwargs` values it takes, under `chat_template_kwargs_accepted`:
for DeepSeek the one given below, for Ergo the one its recording carries, and for Kimi none. Another value, such as
one that turns reasoning off, is refused in the same way. A server that needs a switch the file does not list
cannot make a valid submission until the file lists it.
Every other request field comes from the dataset, such as each turn's `max_tokens`, or from the scenario, such as
streaming. Any other field is refused in the same way, unless `--unsafe-override`. So is an endpoint type other than
`chat`, and so is `--inter-turn-delay-cap-seconds`: a recorded pause is replayed as it was, up to 30 minutes, which
is the scenario's own cap. A few recorded pauses are longer, up to 193 minutes in Kimi's sessions, and are cut to it.

The recording also sets what is sent and when. These are refused in the same way, because each changes one or the
other: `--system-prompt`, `--request-cancellation-rate`, the flags that start a warmup (`--warmup-request-count`,
`--warmup-duration`, `--num-warmup-sessions` and `--agentic-cache-warmup-duration`), `--concurrency-ramp-duration`,
`--request-count` and `--conversation-num`.

The run must write its per-request file, `profile_export.jsonl`, because its figures are worked out from that file. So
`--export-level summary` is refused in the same way. It must also pass `--use-server-token-count`: reply length and the
cap checks compare each reply with a token count that the recording's server made. The file holds a number for each
chunk of each reply, so its size depends on the server: about 8 KB a request where a reply comes in few chunks, and
about 18 KB where it comes token by token. On real runs that was 45 MB for an hour at 16 users, and 195 MB at 256.

Each request carries the recording's reasoning settings and the cap written as `max_tokens` on its turn in the
dataset. On the wire the cap is `max_completion_tokens`, the current OpenAI name, and the request has no `max_tokens`
field. SGLang, vLLM and Dynamo apply it. For a server that reads only `max_tokens`, pass `--use-legacy-max-tokens`.
The model's settings file gives the most any turn may ask for, `max_output_tokens`: a turn that asks for more is sent
with that, and a run held to a model's settings refuses a dataset with a turn that names no cap. No turn of the
published datasets does either. Your server must accept a cap of up to 131,072, and a prompt and cap that together
come to about 900,000 tokens on the longest rungs: for DeepSeek, 555,099 up to 128 users, 610,473 at 256, and 899,439
at 512 and 1,024. A server whose own output limit is lower cuts the longest replies short, which the cap checks
count.

Check in the server's log the longest prompt it will take, before you run. Two numbers set it. One is the context
length, which must be the model's full length: `--max-model-len` on vLLM, `--context-length` on SGLang. The other is
the room in the server's cache, which must hold one whole prompt; with several ranks behind a router, each rank has
its own cache, and the prompt must fit in one. Both limits apply to the prompt and its cap together. The longest
prompts of the 16-user rungs are 522,331 tokens for DeepSeek, 575,331 for Kimi and 721,247 for Ergo; DeepSeek's
reach 866,671 at 512 users. SGLang on a box of eight B200s logged
`context_len=1048576` and `max_total_num_tokens=369920`, and refused every prompt over 369,913 tokens, which is under
the longest prompts of the 16-user rung: it needed more room for its cache, not a longer context. A request the
server refuses as too long is a failed request. Its session goes on, so every later turn that is also too long is
sent, refused and counted as failed too. One such refusal makes the run invalid (`length_refusals`): every request
of the published datasets fits the model's context, so a refusal means the server cannot hold the workload.

Set the server's HTTP keep-alive above the pauses between a user's turns. aiperf reuses a connection that has been
idle for up to 300 seconds, and the recorded pauses are often longer than a few seconds. A server that closes idle
connections sooner will now and then close one just as aiperf sends on it, and that request fails. SGLang's default
is 5 seconds; on a real run at that default, 2 of 7,101 requests failed this way. The environment variable
`SGLANG_TIMEOUT_KEEP_ALIVE=900` raises it on SGLang, and `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900` on vLLM, whose default
is 5 seconds too.

Let the server admit somewhat more requests than you have users: `--max-running-requests` on SGLang,
`--max-num-seqs` on vLLM. A user's subagents run beside its main conversation, so a user can have more than one
request in flight. The most seen at once on real runs was 17 at 16 users, 72 at 64, 272 at 256 and 571 at 512. A
server that admits fewer passes every check and reads slower, since time in its queue counts in pooled speed.

With a router or proxy in front of the server, give aiperf the router's address as `--url`. aiperf also reads the
server's metrics from that address. A router that serves none, as SGLang's does not, leaves the run without them:
the run refuses to start, and nothing is sent. So it does with `--no-server-metrics`, and when one of several
addresses gives none. Start SGLang with `--enable-metrics`. Behind a router, or Dynamo, pass the address of every server
or worker itself, with `--server-metrics <address> <address>`: a router's own metrics do not count. A Dynamo worker gives
its engine's metrics on a port of its own, which is off until you set `DYN_SYSTEM_PORT=<port>` on the worker. For
TensorRT-LLM, start the worker with `--publish-metrics` as well. With
`--unsafe-override` the run goes on as an invalid submission (`engine_metrics_not_read`). A router also has its own time limit for
a request, 1,800 seconds by default on vllm-router: raise it above `--request-timeout-seconds`. A router that
sends a failed request again hides the failure: the client then has a success with a long wait for its first token,
and the server counts more errors than the client has failed requests.

Your server must reason as the recording did, or replies come out much shorter: if it needs another switch to think,
pass it with `--extra-inputs`. For DeepSeek V4.1 Flash on SGLang that is
`--extra-inputs '{"chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}}'`. One SGLang build
we ran reasoned without it, on the `reasoning_effort` each request carries; passing it does no harm. Where a
recording's turns set `chat_template_kwargs` themselves, as every Ergo turn does, the recording's whole value is sent
and yours is not; aiperf warns of this in the log when it loads the dataset. Your server must also report its token
counts in the usage of each reply: the reasoning count as `completion_tokens_details.reasoning_tokens`, which vLLM
reports only with `--reasoning-parser`, or as `reasoning_tokens` at the top level of the usage, as SGLang sends it;
and cached tokens for the cache results to appear, for example `--enable-cache-report` on SGLang.

## What a run does

The sessions of the rung for `N` users sit end to end on one timeline, which is the loop. The users are spaced evenly
along it, and each replays the stretch up to the next user, which is its slice. The log and the files call a user a
lane.

| Stage | What happens | Measured |
| --- | --- | --- |
| Start | Every user sends the first request of its slice at once. It carries the user's whole history, so the server has to read it all. Nothing else goes out until every user has had a successful first reply. | No |
| Slice | Each user replays its slice. | Yes, while measuring |
| Overrun | A user that finishes its slice keeps replaying, so load stays at `N` until the run stops. | In the all-traffic speed, the throughput and the run checks |

When every user has had a successful first reply, the requests held until then go out. Measuring starts 10 minutes
after that. What is sent in those 10 minutes is not measured: every user sends its next request at once, and a
server may still be reading again the histories it dropped during the start. The waits of those 10 minutes still
count for `first_token_wait`. A user whose first request fails sends its next request in its place, and the 10
minutes wait for that one. A first request the
server refuses as too long for its context is not sent again in that way: the refusal counts as that user's first reply, and the run is already invalid by `length_refusals`. From 16 users,
measuring stops 60 minutes later. No new requests go out after that, and the requests in flight finish and count,
unless one reaches `--request-timeout-seconds` first. The quick start's 7,200 is longer than the measuring time, so a
request sent as measuring begins can finish after it stops; with 3,600 it would fail as a timeout at that moment. If
a slice is longer than the measuring time, only its first part is measured. If every user finishes its slice sooner,
they all go on replaying until the 60 minutes are up: the figures on slice requests do not change after that, and the
all-traffic figures and the throughput cover the whole 60 minutes.
Below 16 users there is no 60-minute stop: every user replays its whole slice, so the run measures the whole rung, apart from what is sent before measuring starts. If
some user has still not had a successful first reply 30 minutes into the run, the run stops: its results are written as
an invalid submission, and aiperf exits with code 1. `AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS` raises that limit, to
study a server that starts slowly. A run that changed it is not a valid submission, however it ends.

A run also stops, in the same way, when failed requests show the server is dead: more than 20 requests fail in a row,
or more than 2 × `N` if that is larger; or more than half of the requests that ended in any 2 minutes failed, with at
least 20 ending, or 2 × `N` if that is larger. Either must have held for 10 seconds. Requests that reach
`--request-timeout-seconds` count as failed. Requests that aiperf cancels when it stops a run are not counted, and
neither is a request refused as too long for the context once the server has answered any request: that server is
alive, and the refusal makes the run invalid by `length_refusals` instead.

A server that is gone for a second or two does not stop a run: the requests it failed count against the 1% limit like
any others. After a failed request, that user's next request waits until at least 1 second after the failure, and
no skip of idle time shortens that second, so a server that refuses every connection is not sent the rest of the loop
at once. Other users keep their own pace.

Both rules are judged when a request fails, so a reply never stops a run: a server that rejects part of the first burst
and then answers carries on. The rules stop applying once measuring has ended. A server that refuses every request,
as for a request field it does not accept, is stopped in the same way, so the stop's `detail` carries the last error
the server gave. After a stop, aiperf waits up to 10 seconds for the requests it cancelled and then writes the
results.

Your server's and router's own time limits decide whether a slow start shows as long waits or as failed requests, so
state them with each submission: for example a router's request timeout, or the timeouts between prefill and decode
workers on a server that splits them.

From 16 users, a run lasts 75 to 100 minutes on a server that keeps up: the first requests, 10 minutes before
measuring, 60 minutes of measuring, then the last replies. The start takes as long as the server needs to read every user's history, which is seconds at
1 user and minutes from 16: on one GB300 tray, 8 minutes at 16 users and 24 at 64. A start near 30 minutes, or
first-token waits of many minutes, says the server has too many users. A trial run needs `--benchmark-duration 1500` or more: a 10-minute one ends before measuring starts, and one a little longer can fail `completion` as well, because a user in a recorded pause completes nothing in a window of a few minutes. Below 16 users, a run lasts as long as its slices take. On real servers DeepSeek took 1 to 4 hours
at 1 user, 1 to 2 hours at 4, and 50 to 80 minutes at 8. Kimi took about 5 hours at 1 user and over 3 hours at 4. From 9 to
15 users a run replays the rung of 16 whole, in slices of 1.5 to 2.6 hours of recorded time against 1.4 at 8, so allow up to twice as long as at 8.

Fewer users replay a shorter loop. `sets.dag.jsonl` starts with the shortest rung's sessions, and each longer rung adds
sessions to the one before. The longest rung holds every session, and for some models a second copy of each, whose first
prompt starts with a line naming the copy so no cache serves one copy from the other. Each rung matches all of the model's
published sessions closely; `gaps` in `rungs.json` gives the differences.

## Reading the results

- The two axes are `pooled_speed.all_traffic`, the speed each user gets, and
  `window_throughput.tokens_per_second`, the server's rate. Both count every request in flight inside the measuring
  window, and so do the run checks. Both are described below. The older rates in the same file, such as
  `total_token_throughput`, are over another set of requests and another time base. They read the same at 1 and 16
  users and lower as users grow, by 14% at 512 on one set of real runs: do not plot them against these.
- `Benchmark Duration`, printed at the end of a run and given as `benchmark_duration` in the same file, is not the
  measuring time. It runs from the first measured request to the last measured reply, and so ends when the last user is
  past its slice: 2,889 seconds on a real run that measured for its full 3,600. It does not mean the run was cut short.
  The measuring time is `window_s` in `window_throughput`, and the `Throughput` line gives it.
- The latency and token figures in aiperf's own tables count each user's measured requests only. The figures published
  beside a point's speed are in `request_figures` in `profile_export_aiperf.json`: time to first token, output speed,
  duration and token counts over every successful request in flight while measuring, each one whole. The mean output speed is all the
  tokens over all the time they took, as a plain mean is ruled by the few replies that arrive whole. Those are the
  requests the all-traffic speed and the checks count.
- Rates, such as output tokens per second, divide by the average wall time over which a user was measured, because slices
  overlap without lining up exactly. For a user that finished its slice, that is the time from its first measured request
  to its last reply, plus the parts of the pauses at either end that lie inside the slice (pauses replay in real time),
  plus any idle time skipped in between. The scenario skips any time when no request is in flight or ready. For a user
  still in its slice when measuring stopped, it is the time from the start of measuring to the stop, or to its last reply
  if that came later.
- `measuring_start_s` in `profile_export_aiperf.json` is the time from the run's first request to the start of
  measuring. aiperf also prints it, in minutes, under the Run Checks table.
- `pooled_speed` in `profile_export_aiperf.json` is the speed each user gets: total output tokens, reasoning included,
  divided by the total time users spent waiting on the model, from sending each request to the end of its reply. So
  time to first token counts, a failed request counts its waiting with no tokens, and a user with two requests in
  flight counts both. The tokens are the server's count of each reply. It is given on two counts:
  - `slice_requests`: each user's measured requests, each one whole;
  - `all_traffic`: every request in flight inside the measuring window, clipped to it, the requests users send past
    their slices included. A reply's tokens are spread evenly from its first token to its end.

  `agents` gives each user's tokens, waiting and requests on both counts. The speed published for a point is the one on all traffic, which aiperf prints under the Run Checks
  table.
- `window_throughput` in `profile_export_aiperf.json` is the server's rate over the measuring window, on all
  traffic: input and output tokens per second, cached input included.
  - A request's input tokens count once, when its first token arrives, so a request that is still queued adds none.
    They are the recorded request's count. Where the dataset records none for a turn, they are the server's count,
    and `requests_without_recorded_input` counts those requests.
  - Output tokens are spread evenly from the first token to the end of the reply, as for pooled speed.
  - The time is the window's length plus the idle time the run skipped inside it (`window_s` and `idle_skipped_s`).
- `first_token_waits` in `profile_export_aiperf.json` holds the longest wait for a first token: `longest_s` over every
  request, and `longest_after_first_s` over the requests after each user's first reply, which the `first_token_wait`
  check grades. A user's first request carries its whole history and is sent with every other user's, so it is left
  out of the check, as is one sent again because the first failed. `over_5_minutes` and `over_invalid` count the
  waits over 5 minutes and over the 10 that fail the run. `longest_after_first_reply_tokens` and `longest_after_first_reply_s` give the output
  tokens of the reply that ended the longest of those waits, and the time from its first token to its end. Neither
  is given when that request got no first token, or no token count.
- `request_figures.repeat_speed` in `profile_export_aiperf.json` compares how fast the server answered turns it had already
  been sent in the run with turns it had not. A user that finishes its slice replays turns another user sent before, and
  a server that answered those faster would read a higher speed. `ratio` is near 1 on a server that treats them alike:
  0.97 to 1.27 on 127 healthy runs, with a median of 1.03, and highest on servers with a long queue. It is left out when it
  would rest on under 1,000 seconds of waiting or 100 requests. On a fast server the first-time turns run out early in
  the hour, and the repeats after that have nothing to be compared with: `compared_pct` says how much of the waiting on
  repeats was compared, and on a low share the ratio clears no one. It is not graded.
- `server_silence` in `profile_export_aiperf.json` is the longest time inside the measuring window in which a request
  was in flight and nothing arrived on any request: no chunk of any reply, and no reply ending. `longest_s` is its
  length, `longest_from_s` the seconds into measuring at which it began, and `requests_in_flight` the most
  requests that were waiting at one moment of it. aiperf prints it under the Run Checks table.
  - It is reported and not graded. A server that stops for a few minutes can pass every check: `throughput_collapse`
    needs a 5-minute bin under 0.6 of the median, and `first_token_wait` fails over 600 seconds. This figure shows
    such a stop, to the second.
  - It does not show a server that slows down while some chunks still arrive.
  - It does not show a server that is gone and refuses connections: each request then fails at once, and between
    those requests none is in flight. `failed_requests` shows that.
  - A time under a second is the least it can have been: gaps between a reply's chunks are kept from one second up.
  - A silence is not always a fault. A server that writes nothing while it reads a long prompt is silent for that
    time, for every user at once, at any number of users: SGLang as its cookbook starts it read 43 to 79 seconds on
    valid runs from 4 to 64 users, each time one prompt of 370,000 to 505,000 tokens. A server that mixes reading and
    writing read under 2 seconds. With 1 user, any long read is silence.
  - Sending a request does not end a silence, and neither does a request that fails with no answer, as on a timeout
    or a broken connection. A refusal with an HTTP 4xx status is an answer, and ends one. A 5xx status is not: a
    router gives 500 or 503 for a server behind it that has stopped.
  - Behind a router a stopped server answers with errors where it would be silent. SGLang's router failed most
    requests sent to a stopped server, the long ones, after about 30 seconds with a 500; short ones waited. One
    4-minute stop at 64 users ended the run as `dead_server`, when more than 128 requests failed in a row; the same
    stop again did not, when 90 did. That run measured on: the figure read 240.0 seconds, `throughput_collapse`
    flagged the bin, and `first_token_wait` made the run invalid. The minutes after a stop can do more harm than
    the stop: the router took its workers back one at a time, conversations went to a worker without their history,
    and requests waited up to 838 seconds for a first token. The client's own timeouts do not reach past a router.
  - In a run that was stopped or cancelled, the requests cut at its end have no row in `profile_export.jsonl`. A
    silence that those requests were waiting through can then begin a few seconds late in the figure.
  - Of a reply that failed part-way, `profile_export.jsonl` keeps when its first chunk and its last arrived
    (`first_token_ns` and `last_content_ns` in the row's metadata). Between the two it is taken to be arriving.
  - Its length alone does not tell a stall from a long read: on one system a 50-second freeze through which some
    chunks came read 19.5 seconds, and a healthy server reading long prompts read 22 to 28.
  - It covers the measuring window only. A freeze before measuring starts is not in it.
- `aiperf grade <artifact dir>` grades a run again from `profile_export.jsonl` and `profile_export_aiperf.json`. It
  prints pooled speed, the waits, the longest silence, the run checks and whether the run is a valid submission. The run grades itself
  the same way, from the same file, so the two agree.
  - It takes these from the results file as the run left them: the measuring window and idle skips in `loop_run`,
    `acceptance_length`, and any reason that is not a failed check or a stop. A stop is read from `run_stop`.
  - A check the saved file cannot support, such as looping on an export from before each capped reply's compression
    was written, stays as the run graded it, and its detail says so.
  - `graded_with` names the model whose levels graded the run, and says whether they are that model's or the
    defaults. A run made from a file of your own names no model: pass `--model`, such as `--model kimi-k3.1-pro`, to
    grade it with that model's levels. It stays an invalid submission either way. A name that has no settings file is
    graded with the default levels, without an error.
  - It exits with code 0 whatever the verdict, so read `submission_valid` from its output.
- `loop_run` in `profile_export_aiperf.json` holds what the figures need besides the per-request records: `lanes`, the
  number of users; `slice_turns`, how many of the loop's turns each user sends inside its slice, and
  `slice_turns_before_measuring`, how many of those went out before measuring started; `first_replies_ns`, when every
  user had had its first reply; `window`, when measuring
  started and ended (`start_ns`, `end_ns`, as Unix time in nanoseconds) and what ended it (`ended_by`: `time`,
  `slices`, `stop`, `cancel` or `run_limit`); and `idle_skips`, each stretch of idle time the run skipped, as a time
  and the seconds skipped. The slices sum to one less than the rung's `rung_requests`: the turn on the seam where the
  loop's end meets its start is in no slice, so no user measures it, and it may not be sent at all.
  - A run you interrupted has its `loop_run` as far as it got: the `window` ends at the interrupt, with `ended_by`
    `cancel`. It has `measuring_start_s`. `window_throughput`, the all-traffic speed and the run checks are over that
    window, and the `throughput_collapse` check takes its bins from it. A run interrupted before measuring started
    has a `loop_run` with no `window`, and none of those.
- `run_stop` in `profile_export_aiperf.json` is present when the run was stopped before its end, with a `reason` and a
  `detail`. A stopped run is an invalid submission, with `run_stopped:<reason>` in
  `metadata.submission_invalid_reasons`. The reasons are `first_reply_cap`, `dead_server`, `nothing_measured`, `cached_tokens_not_reported` and
  `run_limit`. `nothing_measured` means a run below 16 users finished every slice in the 10 minutes before
  measuring, which the published datasets are too long for. `run_limit`
  means the run reached `--benchmark-duration`, or a request or session count, before measuring was whole; aiperf
  still exits with code 0 for it.
- `context_overflow_rate_exceeded` in `metadata.submission_invalid_reasons` means the server refused more than 1% of
  the run's requests as too long for its context. One refusal already fails `length_refusals`, so this reason
  comes beside `run_check_failed:length_refusals` and, above 1%, `run_check_failed:failed_requests`.
- `profile_export.jsonl` keeps every request that ended, failed ones included. A request that aiperf cancelled when
  it stopped the run has no row. Requests with `outside_slice: true` were sent for load, or before measuring started:
  they are in the all-traffic speed, the throughput and the run checks, and not in the slice figures. Measured requests carry `slice_lane`. Every request
  carries `lane`, the user that
  sent it, numbered from 0. Each request's `metadata` also carries `reply_end`, which holds the `max_tokens` it was
  sent with and the server's `finish_reason`, and `recorded_tokens`, the recorded prompt and reply token counts of
  its turn.
- A request that overflowed the server's context is in `profile_export.jsonl` with `context_overflow_skip: true` and
  its error. It counts in the `failed_requests` check, the `length_refusals` check, which one refusal fails, and the overflow rate, which is taken over every request the run
  sent. Its waiting counts in pooled speed, as
  any failed request's does, and it is in no latency or token figure.
- `profile_export_aiperf.json` names exactly what ran. `metadata.dataset` gives the file, the commit of the dataset repo it
  came from (`hf_revision`), the SHA-256 of the file's bytes (`file_sha256`) and of `rungs.json` (`rungs_sha256`); a run
  from a file of your own has no `metadata.dataset`. `metadata.aiperf_git_commit` gives aiperf's commit when it runs
  from a git checkout, ending in `-dirty` when the checkout has local edits. `metadata.model_settings` gives the model
  whose settings the run was held to, the `file_sha256` of that settings file, the `sampling` values the run sent and
  `max_output_tokens`. `metadata.changed_settings` lists every `AIPERF_*` environment setting whose value was not its
  default, with the value and the default: the command does not show these. It is empty when none was changed, and the
  end of the run prints the same list. A secret's value is masked. `AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS` and
  `AIPERF_LOOP_MEASURE_MARGIN_SECONDS` have no default of their own, so the scenario's value, which each replaces, is
  given as its default.
  - Six of these settings shape the run, and a run that changes one is not a valid submission. It still runs, with
    `changed_setting:<name>` in `metadata.submission_invalid_reasons`. They are the limit on the start
    (`AIPERF_LOOP_MEASURE_WAIT_CAP_SECONDS`); the 10 minutes before measuring
    (`AIPERF_LOOP_MEASURE_MARGIN_SECONDS`); which errors count as a request too long for the context, and how
    many a run may have (`AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS`, `AIPERF_AGENTX_CONTEXT_OVERFLOW_RATE_LIMIT`);
    the form of each message's content (`AIPERF_ENDPOINT_FORCE_CONTENT_PARTS`); and what a failed subagent request
    stops (`AIPERF_DAG_FAIL_FAST`). The others, such as the connection, session cache and session header settings
    on this page, leave a run valid. `aiperf grade` applies the same rule to a run made before it, from the
    settings that run listed as changed.

The log, `logs/aiperf.log` in the artifact directory, shows how a run ended. `Loop: measured for 3600 s` means measuring stopped at 60 minutes; the warning
`Loop: stopped with ... slices unfinished` that follows it is expected. `Loop: lane ... passed its slice, 0 left` means
every user finished its slice: below 16 users that ends the run, and from 16 users the run goes on to its 60 minutes.
Below 16 users, only the second should appear. If neither appears, the run was stopped before measuring was whole. `Loop: the run reached its own limit` means `--benchmark-duration` came first:
the results are written, as an invalid submission, and do not cover the whole measuring time. The other stops are described above.

A healthy run may log warnings that do not touch its result. These four appeared on valid runs whose counts equalled
the server's: `no prompt-cache read tokens were seen`, on a server that did report its cached tokens;
`Detected N counter reset(s)`, on a server that had not restarted; `Event loop for worker_... is taking too long
to run`, at 256 users; and, at the end of a run,
`PROFILE_COMPLETE relay to 'server_metrics_manager': no answer in 30 s`: aiperf is working out the summary of the
server's metrics, which took 20 s to 3 minutes on real runs, longer after a long run or with many metric series. It
goes on waiting, so do not stop it.

## Run checks

At the end of a run, aiperf grades it with the checks below and prints them in a `Run Checks` table. Each check is ok,
warn or fail, or has no value for one of two reasons:

- `not_reported`: the server left out something the check reads, and the run declared it with `--server-cannot-report`.
  It is a flag. Without the declaration the check fails, except in three cases that are flagged too: engine metrics that
  stopped answering during the run, a run of a model aiperf has no settings file for, and an older run graded again.
  A reply with no token count is a failed request, and any one flags `failed_requests`, because no other check can see
  such a reply. One with no prompt or reasoning count adds none to those checks. Up to 0.5% of replies may lack a
  finish reason.
- `not_applicable`: the check cannot apply to the run, such as a share of replies in a run with none.

A failed check makes the run an invalid submission:
`profile_export_aiperf.json` still holds every result, with `metadata.submission_valid` set to false and one
`run_check_failed:<check>` entry in `metadata.submission_invalid_reasons` per failed check. The checks themselves are under
`run_checks` in the same file. A failed check does not change aiperf's exit code.

Every check but `acceptance_length` is graded from `profile_export.jsonl`, the per-request records. A run whose
records are missing or cannot be read fails the `request_records` check, and its detail says why. So does a run whose
file holds another number of requests than the run counted, a request twice, or a row that names no user. The results
file gives the number the run counted, `request_rows`, and `aiperf grade` fails the same check when the file it reads
holds another number.

A run in which no request ended, such as one stopped because no first reply came, writes no `profile_export.jsonl`.
Its results file is still written, with the stop in `run_stop`, `request_rows` 0 and each of those checks
`not_applicable`. `aiperf grade` grades it the same way from the results file alone.

The turn-by-turn checks grade every reply in flight inside the measuring window: the requests pooled speed counts as
all traffic, those users send past their slices included. In the table, "replies" means those. A server that served
its users' own slices well and the rest of the hour differently would otherwise pass.

| Check | What it measures | Warn | Fail |
| --- | --- | --- | --- |
| `output_vs_recorded` | Output tokens against the recorded reply lengths, summed over the replies. Single replies vary widely, so only the run total is judged. | beyond ±15% | under −20% or over +30% |
| `replies_at_cap` | Share of replies that ran until their cap. Graded only with 3 or more capped replies. The detail says how many stopped below the cap their request asked for: the server cut those. Many of one length mean an output limit of its own; many whose prompt and reply together come to one number of tokens mean the end of its context. | – | > 1% (Kimi: > 0.25%) |
| `output_in_capped_replies` | Share of output tokens in replies that ran until their cap. Graded only with 3 or more capped replies. | – | > 10% |
| `looping_replies` | Share of replies that ran until their cap and whose text zlib shrinks by more than 80%, which marks a loop. | – | > 0.5% |
| `throughput_collapse` | 5-minute bins of output for each request in flight, against the run's median bin. A bin's figure is its output over the time requests were in flight in it, from sending to their end, every request counted: pooled speed, for one bin. Output alone falls when fewer users ask, as when several sit in recorded pauses at once; this figure does not, and it falls when requests wait or fail with nothing arriving. Output is counted in the bin in which it arrived: a reply's tokens are shared equally over its chunks, whose times `profile_export.jsonl` gives. A bin in which no request was in flight reads 0: a run does not wait out idle time, so requests sent in that time were cut when the run ended and left no row. `value` is the number of bins under 0.6 of the median, and the detail also gives how many are under half. For 15 minutes from the first replies, the time in which some user's first reply since then is still on its way is left out: a server that dropped a user's cached history while the requests were held reads it again before it generates. Measuring starts 10 minutes after the first replies, so this can leave out 5 minutes of it at most, and nothing on a server whose users were all answered in those 10 minutes. All of it is left out when some user has sent requests since the first replies and has no reply to any, unless every one was refused as too long. A user's recorded pause is not left out. An export from before the first replies' time was recorded is graded as before, on each user's first measured reply. A bin is counted over the time left in it when that is at least half the bin, and not counted otherwise. The check compares a run with itself, so it shows a fall during the run, not a server that is slow from start to end. | 1 or more bins under 0.6 of the median | 3 or more bins under half the median |
| `time_after_last_content` | Share of the replies' request time after the last chunk with content. Reported, with no level: a reply's waiting runs to the end of its stream, so a stream held open already lowers the speed. | – | – |
| `prompt_vs_recorded` | The server's prompt token count against the recording's, summed over the replies' requests. | – | beyond ±3% |
| `burst_delivery` | Share of replies of 256 tokens or more that arrived faster than 5,000 tokens/s, from the first token to the last content chunk. A server that holds replies back and sends each whole reads 100%. | – | > 50% |
| `reasoning_share` | Reasoning tokens as a share of output tokens, by the server's count, over the replies. A model that reasons, served with reasoning off or not told apart from its answer, reads near 0. | – | < 10% |
| `tool_call_share` | Replies that ended in a tool call, by the server's `finish_reason`, as a share of all replies. About 97 in 100 do in the published recordings. A server with no parser for the model's tool calls returns them as text and reads 0. | – | < 50% |
| `failed_requests` | Share of requests that failed, overflowed the context, or succeeded with no token count, measured or not. A request that aiperf cancels when it stops a run writes no row, so it is not in the share. | > 0.5%, or any success with no token count | > 1% |
| `length_refusals` | Requests the server refused as too long for its context, measured or not. The console warns at the first one, since the run is invalid from then on. aiperf knows a refusal by the words of the server's error, such as `context length` or `maximum context`: a refusal worded another way is a failed request like any other, so look at the errors of a run that fails `failed_requests`. Check the server's context length and the room in its cache (see [Running a point](#running-a-point)). | – | any |
| `cache_misses` | Share of follow-on turns, sent while measuring, that found under half the previous turn's prompt in the server's cache. A follow-on turn continues a conversation whose previous turn the same user had already sent in the run, with a recorded prompt no shorter. Needs the server to report cached tokens (vLLM `--enable-prompt-tokens-details`, SGLang `--enable-cache-report`). A run whose server has been seen to report none stops when measuring is due to start, with the reason `cached_tokens_not_reported`; one that gets to its end without any fails this check. | > 5% | none reported |
| `first_token_wait` | The longest wait for a first token among requests after each user's first reply, measured or not. The detail gives how many waits were over 5 minutes, and how many of those were sent before measuring started. A request that gets no first token waits until its user's next one, or until sending stops, counting only the time that user had a request waiting: the recorded pauses between its requests are left out, so a request the server refuses at once is not a long wait. A request refused as too long for the context counts as a user's first reply. When the longest wait is of a request that got no first token, the detail says how many of that user's requests in a row it runs over: such a wait is their time added up, not one request's. A reply that fails after its first token has waited only until that token. The detail gives the output tokens of the reply after the longest wait, and its time from first token to end. A reply of 256 tokens or more that came faster than 5,000 tokens/s, as in `burst_delivery`, arrived whole: the server had generated it before sending anything. The detail then gives the time it takes to write that reply at the run's own speed. Where that accounts for the wait, an engine build that streams such replies would not show it; where the wait is much longer, writing does not explain the rest. It is graded the same. | – | > 10 minutes |
| `fairness` | How evenly the server treated the users, out of 100. Each user's waiting is set against what requests of similar size took on average in the same run. Graded on a run of two users or more that measured to its end. See below. | – | < 90 |
| `completion` | Users who completed no request that was in flight inside the measuring window. A reply sent while measuring and still coming when it stops is left to finish, and counts. | – | any |
| `acceptance_length` | Speculative-decoding acceptance length, from SGLang, vLLM or TensorRT-LLM metrics, or vLLM's per-request stats. Flagged when none was given and the run does not show whether the server uses speculative decoding: its engine's metrics were not read, stopped answering a minute or more before the run ended, or were declared with `--server-cannot-report metrics`. Metrics that were read and hold none are no flag: a server with no speculative decoding has none to report, and the submission says whether it uses any. | engine's metrics not read | – |

A server that leaves out something a check needs fails the run: the engine's own metrics (the run does not start),
cached tokens, reasoning tokens, prompt tokens, or a finish reason on more than 0.5% of replies. Up to 0.5% may lack
one, and `replies_at_cap` counts those as capped. For an engine that has no way to report one of these, pass
`--server-cannot-report` with its name (`metrics`, `cached_tokens`, `reasoning_tokens`, `prompt_tokens` or
`finish_reasons`) and say why in the submission. The run is then valid with a `not_reported` flag, whose detail says it
was declared, and the declaration is in `metadata.server_cannot_report`. `aiperf grade` flags an older run for a missing
field and does not fail it: the client that made it may be what left the field out. `usage_sample` in
`profile_export.jsonl` is the server's usage block as it was sent, on two replies of each record processor: the first,
and the first that follows on from a turn it had seen, which should have cached tokens.

`run_checks_slice_requests` in the same file holds the turn-by-turn checks (`output_vs_recorded`, `replies_at_cap`,
`output_in_capped_replies`, `looping_replies`, `time_after_last_content`, `prompt_vs_recorded`, `burst_delivery`,
`reasoning_share` and `tool_call_share`) graded a second time, on each user's measured requests alone: the requests
pooled speed counts as slice requests. `completion` is graded there as: every user with a slice turn left to measure
completes a measured request. These are for finding faults, and are not part of the verdict. A run graded from an export that gives no measuring window has its measured
replies graded in the verdict.

A reply ran until its cap when the server reports `finish_reason` `length`, or when it reaches the `max_tokens` sent
with its request. The first catches a server that applies a lower cap of its own.

`fairness` finds a server that serves some users much worse than others, which an average speed can hide. It uses
nothing from outside the run:

1. Each request is given the time that requests like it took on average in this run. Up to the first token, that is
   requests with as many new prompt tokens, those past the user's previous turn. After it, it is the time for each token
   of requests with a prompt as long. "Like it" means in the same tenth of the run's requests, sorted by size.
2. Each user's waiting is compared with the time its requests were given. A user that waited twice as long got half the
   service.
3. A slow user raises the averages of its own requests, which would partly hide it. So steps 1 and 2 are repeated, each
   time with every user's slowness taken out of the averages.

The score is 100 when every user got the same service. It falls as more users are served worse than the rest, and the
worse they are. If all users send alike work, it reads:

| Users served slowly | 2 times slower | 3 times | 5 times | 10 times |
|---|---|---|---|---|
| Half of them | 89 | 75 | 56 | 33 |
| One in 8 | 95 | 87 | 74 | 53 |
| One of 16 | 97 | 93 | 84 | 68 |
| One of 32 | 99 | 96 | 91 | 80 |
| One of 256 | 99.8 | 99.5 | 99 | 97 |

On 348 healthy runs of 2 to 512 users it read 96.3 or more. On nine runs where users were slowed on purpose, or kept
waiting by the server's scheduling, it read 25 to 88.

- A server that is slow for every user alike scores 100: the speed shows that.
- One badly served user among many hardly moves the score, as the table shows. With one of 64 users at half the others'
  speed it read 97.6. `request_figures.fairness` gives the service of the slowest and the fastest user as a share of the
  middle user's. Healthy runs read as low as 39 for the slowest, so that is not graded. A wait of over 10 minutes for a
  first token fails the run by `first_token_wait`.
- A few users served much better than the rest lower the score in the same way. The detail names the user furthest from
  the rest.
- A server made of several copies of the model has to spread the users evenly over them. If each user is tied to one
  copy, and some copies get more users than others, those users are slower and the run can fail. A trial run that is cut
  short is not graded, but `request_figures.fairness` still gives its score.
- A run with under 500 requests in the measuring window is not graded.

`throughput_collapse` compares each bin with the run's own median bin. It sees a fall during a run, and not a run
that is slow from its start to its end: that run has no low bin. Its flag is set to come early: it tells you where
to look, and does not make a run invalid. Its detail gives the lowest bin as a share of the median and when it
began, whether or not it is under the line. On 180 healthy real runs, from 1 to 512 users, the lowest bin was 0.58
or more, and 0.89 or more from 128 users. The four under 0.65 were all one kind of server, at 16 and 32 users: one
that writes for no user while it reads a long prompt, and reads slowly. Such a server is flagged now and then with
nothing wrong. Faults made on real servers read lower: a server stopped for 4 minutes 0.06 to 0.19, or 0.50 when
the stop fell across two bins; starved to a third of its speed for 4 minutes, 0.10 to 0.55; at half speed for 10
minutes, 0.45 and 0.48; and with one of two servers behind a router stopped for 4 minutes, 0.46. It does not show
everything. A crawl of 4 minutes that fell evenly across two bins read 0.68, and passed. A fault inside the settling
time does not show in it: a server that froze for 105 seconds as measuring began read 0.91. Nor does a stop that
ends the run: the bins reach only to the start of the last measured request. A request that is cut when a run ends
leaves no row and so no time in flight: when a server stops for good in the last minutes, the last bin is read from
the requests that did end, and can read as healthy. And on a server that is full, a bin in which more users ask at
once reads lower with nothing wrong, as each waits longer; on the healthy runs here that took no bin under the line.

Each check's levels come from the model's settings file, under `checks`. The table gives the levels in the three
files. A model with no settings file is graded with the table's levels, without Kimi's and without a level for
`reasoning_share` or `tool_call_share`. A check that a settings file states replaces the client's levels for that check whole, so a file
states every level of a check it names. A settings file is checked when a run starts: it must set exactly the seven
sampling fields, and name only checks that exist.

`output_vs_recorded` and `prompt_vs_recorded` need the recorded token counts on each turn (see below). When
`acceptance_length` has no value, its detail says whether no server metrics were collected, the metrics URL was
unreachable, or the metrics had no acceptance-length series.

Two outputs help explain a failed check:

- `run_diagnostics` in `profile_export_aiperf.json` compares the measured replies with the recording on the same turns.
  It covers each user's slice requests alone, so a check that failed on replies sent past slices may not show in it:
  the median, 90th and 99th percentile reply lengths and the shares of 2,048 and 4,096 tokens or more, for both. It also
  counts the capped replies whose recorded reply reached `max_tokens` too, and where the capped replies were cut off:
  in reasoning, the answer or a tool call. Lengths that match the recording up to the 90th percentile mean the server
  reasons like the recorded model, and capped replies come from its run-to-run variation.
- `profile_export_capped_replies.jsonl`, written only when some reply ran until its cap, has one line per such reply,
  measured or not: its turn,
  `max_tokens`, output and reasoning tokens, the recorded reply length, `finish_reason`, where it was cut off, how much
  zlib shrinks its text, and the last 2,000 characters of its text. Read it to tell long reasoning from a loop.

## Dataset format

The dataset is `dag_jsonl` with these additions on each turn:

- `timestamp`, in milliseconds, on the loop's timeline. This is how far along the loop the turn sits, assuming a fixed
  server speed, so that users can be spaced evenly by time.
- `output_tokens` and `input_tokens`, optional: the completion and prompt tokens of the recorded request, as the recording
  server counted them. They are not sent; the run checks compare the server's counts with them.

To run your own file, use `--input-file <file> --custom-dataset-type dag_jsonl` in place of `--public-dataset` and
`--hf-subset`. Every turn needs a `timestamp`. Such a run is not a valid submission: it has `dataset_not_published` in
`metadata.submission_invalid_reasons`, and so does a run whose results name another version of the dataset, when
`aiperf grade` grades it.
