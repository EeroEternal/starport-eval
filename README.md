# starport-eval

**Agentic inference & coding-agent evaluation benchmark for [Starport](../starport) + Nebula + XEngine.**

Tests whether a Starport deployment (`client → Starport gateway → Starport node → Nebula → XEngine`) is fast, accurate, cache-efficient, and reliable under both **AgentX-style multi-turn serving workloads** and **real coding agents** (**DeepSeek Harness `dsh`**, **Pi Coding Agent `pi.dev`**, and an instrumented OpenAI ReAct agent).

## What It Evaluates

1. **Fail-Stop Contract & Router Gates (`starport-eval gate`)**
   - Unauthenticated `401` rejection & exact `/v1/models` catalog/owner identity
   - Non-streaming JSON + streaming SSE parity, `[DONE]` termination, and Starport `stream_options.include_usage` accounting
   - Streaming OpenAI `tool_calls` reassembly & multi-turn tool-result round-trip (critical for `dsh`, `pi`, and coding agents)
   - Long-context needle-in-haystack recall + warm prefix-cache reuse check
   - Optional **`starport observe` parity audit** reconciling client metrics against Starport's SQLite `starport.v1` JSONL rows (`missing_usage == 0`)

2. **AgentX-Inspired Agentic Serving Benchmark (`starport-eval agentx`)**
   - Learned from **SemiAnalysis InferenceX / `agentx-harness`**:
     - Per-session cache-busting markers (`[rid:<hash>]`) to avoid artificial cross-user cache hits
     - Byte-identical growing prefixes across multi-turn sessions + concurrent **subagent fan-out branches**
     - Realistic inter-turn tool/think pauses (`max(0, trace_delay - api_elapsed)`)
     - **Theoretical Prefix Cache Hit Rate** vs **Observed Cache Hit Rate** & **Warm/Cold TTFT Speedup** (exposes KV-cache eviction or multi-replica cache thrashing under Starport's stateless `(active+1)/(capacity*weight)` router!)
     - Concurrency sweep charting **User Interactivity (`tok/s`) vs Output Throughput (`tok/s`)** and detecting the latency "knee"
     - Tracks request payload bytes against Starport's 4 MiB `DefaultBodyLimit` (`HTTP 413`)

3. **Real Coding Agent End-to-End Suite (`starport-eval agent`)**
   - Drives real **`dsh`** (`dsh --profile headless --patch ... --json`), real **`pi`** (`pi --agent-dir ... --mode json -p`), and **`builtin`** (4-tool ReAct reference agent) against Starport HTTPS with `NODE_EXTRA_CA_CERTS` and scrubbed proxy env vars
   - Runs isolated workspaces with **deterministic programmatic verifiers** (unit tests & exact JSON artifacts — zero LLM-as-judge):
     - `bugfix_token_bucket` — fix token-bucket edge cases
     - `sse_frame_reassembly` — fix incremental SSE chunk/CRLF/usage parsing
     - `multi_file_router_weight` — implement Starport-style weighted replica selection across files
     - `log_forensics_needle` — inspect multi-shard `starport.v1` telemetry logs and emit `report.json`
   - Supports concurrent agent swarms (`--concurrency N`) to measure pass-rate stability, queue stalls, and 429/503 behavior under simultaneous coding agents

4. **Stack Overhead Comparison & Scorecard (`starport-eval compare`)**
   - Compare **Starport Gateway → Node → Nebula → XEngine** against **direct XEngine** or **Nebula** (or candidate vs incumbent) to quantify exact router overhead (`Δ Warm TTFT`, `Δ Interactivity`, `Δ Output tok/s`, `Δ Cache Hit`, `Δ Agent Pass Rate`)
   - Emits privacy-scrubbed `starport.eval.v1` JSON receipts and Markdown reports with a `GOOD` / `ACCEPTABLE_WITH_CAVEATS` / `FAIL` scorecard

## Install

```bash
cd ~/dev/starport-eval
uv sync --extra dev
```

## Quickstart

### 1. Inspect available profiles, tasks, and local agent binaries
```bash
uv run starport-eval list
```

### 2. Run a self-contained local demo against the real `~/dev/starport` binary
Boots local Mock XEngine + Mock Nebula + **real Starport Node + real Starport Gateway over TLS**, issues a real tenant key, verifies `starport observe`, runs AgentX sweep + coding agents:
```bash
uv run starport-eval local-demo --harnesses builtin,pi,dsh --replicas 1
```
Try `--replicas 2` to see how Starport's stateless load balancer affects multi-replica KV prefix cache capture!

### 3. Evaluate a live Starport + Nebula + XEngine deployment
```bash
uv run starport-eval full \
  --base-url https://gateway.example.org/v1 \
  --ca-file ~/.config/starport/ca.pem \
  --key-file ~/.config/starport/team-a.key \
  --model Qwen3.8-Flash-Next \
  --label starport-qwen38 \
  --hardware 8x5090-TP8 \
  --profile coding-session \
  --concurrencies 1,2,4,8 \
  --harnesses builtin,pi,dsh \
  --tasks all \
  --output results/starport_qwen38.json \
  --markdown-out results/starport_qwen38.md
```

### 4. Quantify Starport + Nebula overhead vs Direct XEngine
```bash
# Baseline directly against XEngine
uv run starport-eval full \
  --base-url http://127.0.0.1:8000/v1 \
  --no-auth --expected-owner xengine \
  --stack-layer xengine --label xengine-direct \
  --model Qwen3.8-Flash-Next \
  --concurrencies 1,2,4 \
  --harnesses builtin,pi,dsh \
  --output results/xengine_direct.json

# Compare Starport vs direct XEngine
uv run starport-eval compare results/starport_qwen38.json \
  --baseline results/xengine_direct.json \
  --markdown-out results/starport_vs_xengine.md
```

### Controlled long-context and tool timing tests

Use a dedicated Starport test tenant and an isolated usage database. Concurrent
unrelated traffic invalidates exact row and usage comparisons. Gate and AgentX
commands support an explicit `--disable-thinking` experiment on compatible
models. It sets `chat_template_kwargs.enable_thinking=false` and marks the label.

For `gate`, compare the same `--needle-tokens` with `--needle-output-tokens 64`
and `--needle-output-tokens 256`. The output allowance applies only to the
two recall requests. The default `--needle-kind passkey` tests a synthetic
verification code. Run `--needle-kind label` separately to check a neutral
shipping identifier. The warm request keeps the archive and asks a new question
without copying an answer. Passing requires both recalls and reported cache
reuse. Inspect actual prompt tokens, finish reasons and both recall flags.
A refusal or truncation on the original task remains a failure there.

The streaming tool gate separates the first delta (including reasoning), the
first tool name or argument fragment, and the time to a complete first response.
These values are milliseconds from request start. They are distinct from the
round trip including the tool result. For replica comparisons, keep weights,
hardware, prompt distribution and token budgets fixed. Use fresh session IDs
and reverse the order on a second seed. Check high-percentile latencies and
the observe audit in addition to throughput.

### Isolated XEngine measurements

For `agentx`, repeat `--xengine-metrics-port PORT` once per isolated replica
in a fixed order. Each concurrency point records counter differences and KV
occupancy at its boundaries in `agentx.points[].xengine`. The collector reads
loopback HTTP directly outside the timed section. It sends no gateway credentials
and saves no addresses or metric labels. Keep other clients off the instances.
Busy boundaries, missing counters and observed resets invalidate collection.
Restarts between snapshots may go undetected. KV samples do not measure peak
memory and summed step durations across replicas are not elapsed time.

With an AgentX observation audit, token parity compares HTTP 200 totals.
Non-200 tokens are reported separately and any audited non-200 response
still fails reliability. A pre-routing rejection can leave no observation.
The audit reports the row gap as `unobserved` and checks successful usage
separately. Missing rows prevent per-point replica attribution and fail
reliability even when token totals match.

For multi-replica telemetry, unchanged counters
produce an explicit `{"idle": true}` entry. A fully idle point fails collection.

### Compatibility and resource experiments

Run `scripts/switch-models HTTPS_BASE_V1 CA_FILE KEY_FILE MODEL_A MODEL_B NEW_DIR`
against a dedicated two-model gateway. The script sends 24 arithmetic probes,
pairing the two models concurrently for each text or multipart and JSON or SSE
combination. It checks model identity, exact digits, completion, and usage.
The output directory contains summaries without generated text or credentials.

Use `scripts/sample-engine NEW_DIR GPU_INDICES LOOPBACK_PORTS COMMAND [ARG...]`
to wrap one isolated AgentX sweep. Both index and port lists use commas.
Supply the ports in the same order as the receipt. This requires Bash, jq,
curl, NVIDIA SMI and loopback access to XEngine metrics and admin step stats.
Use dedicated devices with no unrelated work. The wrapper samples memory at
200 ms intervals and KV and queue gauges about five times per second. It takes
step counters before and after the command. The measured maxima are samples
over the complete sweep. They do not capture every allocation. Pass NEW_DIR
as the optional final argument of Evolith's starport-wave for interval checks.
Keep raw sample directories private.

When all replicas expose speculative mixed planning counters, phase-summary
sums their interval deltas. `spec_mixed_staged` counts staged mixed plans and
`spec_mixed_decode_fallback` counts plans that fell back to decode only.
Neither counts rejected attempts or establishes worker completion. Older
engines omit both fields. Partial coverage fails the summary.

When XEngine reports first-token timing, phase-summary requires all replicas
to report it. The sorted nonzero split counts must match the sorted gateway
request counts. Idle replicas must have zero deltas. This checks coverage
without assuming gateway names identify the order of engine ports.
`first_schedule_wait_mean_ms` measures scheduler permit to the start of
the first admitting step. `schedule_to_first_token_mean_ms` includes all
remaining work up to the first generated token, including batch waits and
prefill. Both are request-weighted means across the window. They cannot be
subtracted from client P95 or used to infer individual kernel durations.

Entire speculative decoding or APC metric groups may be absent when disabled.
A partial group or change in capabilities during a point fails collection.
AgentX reports request counts by replica per point after successful observation
reconciliation. The reader expects ordered, contiguous observations from an
isolated database and stops at a budget of 100 full pages.

### Mixed traffic and restart checks

Run `scripts/mixed-agentx HTTPS_BASE_V1 CA_FILE KEY_FILE BIN GATEWAY_DIR NEW_DIR MODEL MODEL [...]`
with the installed `starport-eval` command on PATH. It runs two quick session
lanes per model concurrently, eight sessions per lane. Set SEED for repeated
runs. The wrapper reconciles the isolated gateway window by model, with an
upper bound of one observation page per trial. The individual clients do
not audit each other’s traffic. Each rate is per model over its own interval,
so do not add the rates to infer concurrent throughput.

For an isolated, single-replica gateway before rollout, run
`scripts/prime-replica HTTPS_BASE_V1 CA_FILE KEY_FILE BIN GATEWAY_DIR MODEL PROFILE VALIDATION_P95_MS NEW_DIR`.
It executes one synthetic session and checks a second session with a new seed.
Both sessions must complete on the same replica with token parity. This
consumes real GPU time and metered usage. Keep the gateway account separate
from user billing. The result is a smoke check, never deployment approval.
The script does not add the replica to a production pool or change readiness.

To replay reconciliation without sending traffic, run
`scripts/mixed-audit RUN_DIR START_CURSOR MODEL_COUNT`. The starting cursor
is saved in `start.cursor`. The report separates request failures from token
mismatches. The runner rejects either condition. Run the synthetic audit
checks with `bash tests/test_mixed_audit.sh`.

The observation stream starts after a backend reservation. A request refused
before routing can have a client status without an observation. Keep these
windows failed and compare the captured status counts against the row count.
Do not infer token loss or billable usage from a row-count gap alone.

### Paired AgentX sweeps

Run `scripts/paired-agentx NEW_DIR 11,12 16,18,20 ./driver settings.json`.
Supply an executable that receives `ARM SEED LANES_CSV RECEIPT_PATH`, selects
the corresponding isolated gateway and writes one AgentX JSON receipt there.
It should exit nonzero on failure. Supply at least two distinct seeds and
one or more distinct lane counts. On alternate seeds the runner reverses
both arm and lane order. The runner checks matching targets,
profiles, session counts, requested seeds, lanes and metering parity. A failure
leaves the partial directory in place. Use a fresh directory to repeat.

Optional settings describe **externally provisioned** identical replicas.
They label the experiment and do not configure or verify the server.
Before launching the driver, the runner checks that each arm uses a positive
integer draft length, a boolean pressure flag and a step from the strictly
increasing positive integer grid.
A failed turn, incomplete stream, unfinished session, non-200 response or
request-count mismatch prevents completion even if token totals match.

```json
{"steps":[4096,6144,8192],
 "control":{"step":8192,"draft":3,"pressure":false},
 "candidate":{"step":8192,"draft":3,"pressure":true}}
```

Archive the exact receipt bytes with their engine samples via Evolith
`scripts/starport-wave`. After `complete` appears, pass the generated
`campaign.json` to `scripts/starport-next`. Completion means the pair ran,
not that it met performance or quality requirements.

### Timing a single concurrency point

On a dedicated gateway with timing support, record the latest observation ID
before one AgentX point, then save `starport timing --after ID` from the same
gateway after the run. Collect per-replica counters with `scripts/sample-engine`
using the same replica order as AgentX. Run
`scripts/phase-summary RECEIPT TIMING_JSONL SAMPLE_DIR` for a window with
complete streamed output. The cursor range must fit one 10000-row page.
An idle replica requires zero steps and zero measured durations. At least one replica must be active.
Queue time is removed per request before computing P95. Gateway timing starts
after authentication, while AgentX measures client latency. Step times are
aggregate wall time across replicas. Mixed steps are separate and never
charged to both prefill and decode. Old engines without these counters still
support sampling but cannot provide a phase summary.

For a batch-dependent draft trial, add a strictly increasing
`"batch_thresholds":[4,6,8]` grid to paired settings and
`"high_batch":{"threshold":6,"tokens":2}` to a draft-3 candidate.
Configure the driver to launch that arm with
`--spec-high-batch-threshold 6 --spec-high-batch-tokens 2`.
Use a common model, backend, method and version across the pair.

### First-token tie experiments

For a gateway configured with `first_token_ties`, label the matching arm
with `"pressure":false,"pressure_ties":true`. Omit `pressure_ties` for other
policies. Paired AgentX rejects ambiguous labels before starting the driver.
Settings record the experiment. The driver remains responsible for applying
the selected policy to the target model.

For conditional tie breaking, add a sorted, unique integer percentage grid
such as `"pressure_thresholds":[40,50]` to the settings file and a matching
`"pressure_at_percent":40` to the tie-only arm. Only 1 through 99 are valid.
Record the actual pre-placement slot threshold configured on the gateway.

With instrumented gateways, `scripts/phase-summary` includes `tie_decisions`
for a complete single-policy timing window. Add `below` and `active` to
recover the request count. `changed` is a subset of active placements whose
selected replica differed from the ordinary choice on the same snapshot.
The summary rejects partial or unknown decision coverage. If every decision
is missing or null, it preserves the historical summary format.

### Speculative mixed-step experiments

Use a sorted unique grid such as `"spec_mixed_grid":[2048,4096]` and add
`"spec_mixed_tokens":4096` to the candidate. This value must fit the arm's
step budget. The driver must apply `--spec-mixed-prefill` together with
`--max-mixed-step-tokens 4096` on a compatible XEngine backend. For a control
without this field ensure that speculative mixed prefill is disabled,
including any backend defaults. Verify model quality separately. The setting
describes the launch configuration and does not measure runtime activation.
