---
name: pypto-serving-bench
description: Benchmark PyPTO Serving on one Ascend host, especially DeepSeek V4 DP8 EP8 on A3. Use for controlled CPU affinity comparisons, decode jitter, throughput, TTFT, TPOT and ITL measurements.
---

# Single-host PyPTO Serving benchmark

## Capture a diagnostic pair

Use the bundled Python 3.10+ standard-library tools on the Linux server. For official
score runs leave tracing off and follow the workload section below. Collect an
additional instrumented off/apply pair at the same concurrency on the first visit.
Follow the sibling pypto-serving-affinity skill for preview and placement checks.

1. Inside each fresh server job, before the original launch command, set these
   variables. Repeat with MODE=apply after stopping the baseline. Use a new log
   and directory per start. Keep the original task-submit, model and ring options.

```bash
MODE=off
export PYPTO_SERVING_CPU_BINDING="$MODE"
export PYPTO_SERVING_DECODE_METRICS_DIR="$(mktemp -d)"
echo "steps=$PYPTO_SERVING_DECODE_METRICS_DIR mode=$MODE"
# Launch the original command with both streams redirected to a fresh server log.
```

2. Warm every replica with a decode request. In a second shell in the same PID
   and clock namespace, set SERVER_PID to the frontend owning the workers, STEPS
   to the printed directory, LOG to this run's server log and MODE to off or apply.
   Check the direct children with pstree. Supply optional Sub Worker PIDs using
   --sub-pids PID ... before the delimiter. Other direct children of each worker
   are counted as chips. Never infer device IDs from their PID order.
   Reserve separate CLIENT_CPUS and MONITOR_CPUS outside the server CPU budget.
   Set BASE_URL, MODEL, TOKENIZER and PAIR (new directory per matched pair).
   Use the same command for both arms. The collector creates OUT itself.

```bash
TOOLS=.agents/skills/pypto-serving-bench/scripts
OUT="$PAIR/$MODE"
taskset -c "$MONITOR_CPUS" python "$TOOLS/collect.py" \
  --server "$SERVER_PID" --steps "$STEPS" --log "$LOG" --mode "$MODE" \
  --case dsv4-128-512-c8-seed42 --out "$OUT" --replicas 1 --chips 8 --interval 1 \
  -- taskset -c "$CLIENT_CPUS" vllm bench serve \
  --backend vllm --base-url "$BASE_URL" --endpoint /v1/completions \
  --model "$MODEL" --tokenizer "$TOKENIZER" --seed 42 --temperature 0 \
  --dataset-name random --random-input-len 128 --random-output-len 512 \
  --ignore-eos --max-concurrency 8 --num-prompts 80 --request-rate inf \
  --save-result --result-dir "$OUT" --result-filename bench.json
```

3. Check each exit status. Never reuse a partial directory. The command after
   -- must stay in the foreground. For an external client, wrap a synchronized
   foreground wait covering the measured interval and copy its vLLM summary to
   bench.json. Keep raw prompts and generated text out of shared reports.
   Check installed flags before launch. After both captures, run:

```bash
python "$TOOLS/compare.py" "$PAIR/off" "$PAIR/apply" "$PAIR/comparison.html"
```

Read comparison.html offline. Preserve process_tree.json, cpu_topology.json,
thread_affinity.json (PID/TID/start tick to successive masks), threads.csv,
decode_steps.jsonl, bench.json and run.json per arm. CSV rows are per-thread
deltas, runtime and wait in ns, stamp in monotonic ns. Missing counters stay blank.
Short-lived threads between samples can be missed. The client window includes
startup, warmup probes and drain. Repeat with a longer steady workload if those
dominate. The tool checks worker environment, PID counts and apply masks at the
boundaries and on sampled changes. Inspect the CSV for load-time behavior. Review client options and
server revisions separately. Matching case labels do not verify configuration.
No NPU trace is inferred from host counters. See the decision table below.

## Freeze the experiment

- Record the actual Serving, pypto-lib, PyPTO, Simpler, CANN and model revisions,
  local patches, device order, kernel cache state, clock/temperature and competing load.
  Check hidden local changes with `git ls-files -v` and the actual submodule HEAD.
- Use the deployment's known working launch command. Preserve task-submit allocation,
  all PTO2_RING_* settings and model flags. For DSv4 A3 start with DP8 EP8, MTP1,
  greedy sampling, async scheduling and prefix caching disabled when supported.
  Record the accepted draft fraction and actual generated tokens. Do not compare
  different sampling or MTP settings as a binding improvement.
- Save `lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE`, `npu-smi info -m`,
  `npu-smi info -t topo` and Cpus_allowed_list from /proc/self/status inside the job.
  Keep client and telemetry on separate physical cores. Give every server run the
  same initial CPU set, ideally one logical CPU per core. Isolate independent services
  with separate cpusets. Keep other affinity tools off.

## Check the treatment

Set PYPTO_SERVING_CPU_BINDING in the server environment before each fresh start.
Use off for baseline, preview to check device IDs, CPU lists and child PIDs without
changing affinity, then apply. Preview still loads the model. For explicit locality
set PYPTO_SERVING_DEVICE_NUMA to a JSON object mapping every configured device ID
to a verified NUMA node. Omit it for sorted global slicing. PYPTO_SERVING_WORKER_CORES
overrides the host core count per replica. Keep these settings fixed across pairs.

Check the same deterministic smoke request first. During warmup and load inspect
`pstree -ap "$SERVER_PID"` and /proc/PID/task/TID/status for all worker and chip
threads. Check allowed CPU masks, including late threads. Reject skipped, rolled
back, unchanged or conflicting treatments. Keep the frontend in the same launch
budget across arms. Record CPU migrations, involuntary context switches and runqueue
wait deltas per thousand generated tokens using pidstat, perf or /proc when available.

## Run the fixed workload

For offline diagnosis use PyPTO Serving's own CLI with an identical prompt, generation
config and warmed kernels. Record steady decode step time separately from TPOT.
Use vLLM only as an HTTP client for the online test. Check the installed CLI flags
and /v1/models first. Set MODEL to the served ID and TOKENIZER to the matching path.
Use a unique OUT per trial and concurrency. Keep the client version, seed and request
order fixed. Archive the request trace when available. For a real workload replay
the same authorized, sanitized requests in both arms.

```bash
mkdir -p "$OUT"
for c in 1 8 32; do
  mkdir -p "$OUT/c$c"
  taskset -c "$CLIENT_CPUS" vllm bench serve \
    --backend vllm --base-url "$BASE_URL" --endpoint /v1/completions \
    --model "$MODEL" --tokenizer "$TOKENIZER" --seed 42 \
    --dataset-name random --random-input-len 128 --random-output-len 512 \
    --temperature 0 --ignore-eos --max-concurrency "$c" --request-rate inf \
    --num-prompts "$((c == 1 ? 20 : 10*c))" \
    --save-result --save-detailed --result-dir "$OUT/c$c" || exit 1
done
```

Check actual lengths and errors. Respect context and KV limits. Use these small runs
for screening. Increase to at least 1000 successful requests per arm for request P99
or label it exploratory. Add 1024/256 and 4096/32 input/output cases for regression
checks. Use identical warmup before each measurement and exclude compilation.

## Compare

Measure baseline repeatability first. Alternate off/apply then apply/off, restarting
the service each time, targeting five independent pairs. Report raw per-run values,
paired median changes and dispersion. Throughput gain is 100*(on/off-1), latency
reduction is 100*(1-on/off). Include successful and failed requests, actual output
tokens/s, mean and P99 TTFT, TPOT and ITL. Streaming chunks can contain multiple
tokens. Compare with server step timings. Flag effects within baseline noise as
inconclusive. Profile separate matched runs only for diagnosis of host dispatch,
inter-step gaps and chip skew. Do not generalize one host to multi-node PD.

## Diagnose flat or negative results

Collect evidence in **both** arms from the first comparison. Keep the public
score runs free of tracing. For matched diagnostic runs, set the following
inside each server job **before** launch, using a fresh directory per restart.

```bash
export PYPTO_SERVING_DECODE_METRICS_DIR="$(mktemp -d)"
echo "$PYPTO_SERVING_DECODE_METRICS_DIR"
```

Save decode-steps.*.jsonl and mark the measured interval after warmup. Unset the
variable for score runs. This recorder writes each batch synchronously. Check
that both arms emitted records. For PD, keep P and the router unchanged, apply
only on D, and capture P delivery, KV transfer completion and D admission if
available. If D is underfed, replay a fixed number of long active decodes on
one host to isolate scheduling from PD transport.

### Locate lost time

1. Verify the actual treatment. Save per-thread CPU masks in BOTH arms under
   load, including the frontend. Use the pypto-serving-affinity verifier for
   apply. Baseline and treatment must have the same launch mask. If off allows
   SMT siblings and apply removes them, repeat off with one sibling per core
   to separate the SMT effect. Record any same-host client contention.
2. Compare like work. Group JSONL by worker, mode, len(requests) and
   prefill_requests. Report bucket counts and accepted tokens per request per
   step. Check proposed_drafts and actual client output lengths. Accepted counts
   precede clipping and may include the normal token. Do not divide them by
   proposed_drafts as an MTP acceptance rate. Report changes in batch mix
   separately. Flag unmatched buckets.
3. Within each worker, sort by start_ns. Compare step_time_ms and the interval
   between consecutive starts. Track uncovered time as max(0, start_ns minus
   maximum prior end_ns) within a continuous busy window, excluding warmup and
   request gaps. Track overlapping steps too. The recorder measures host
   dispatch through reclaim, including waits. Overlap can hide launch stalls.
   Neither uncovered time nor step_time_ms measures NPU idle or kernel time.
4. Collect scheduling deltas for the SAME steady interval. Use fresh PIDs in
   each arm. Include the frontend, Serving Worker, every chip and any subs.
   Save PID, TID, role, PPid and allowed CPU list. Use the live server's PID
   namespace. For short diagnostic windows start with the following commands.

```bash
# PIDS is the comma-separated list from the current process tree.
pstree -ap "$SERVER_PID"
pidstat -t -u -w -p "$PIDS" 1 60 > "$OUT/pidstat.txt"
```

   Also snapshot /proc/PID/task/TID/schedstat and status before and after the
   window. Compare per-TID deltas in runtime and runnable wait (fields 1 and 2,
   ns), nonvoluntary_ctxt_switches and sched nr_migrations when available.
   Normalize by completed tokens or steps, report the worst chip alongside the
   median, and exclude reused or exited TIDs. Mark disabled kernel counters
   unavailable. A busy mailbox poller can use a full core without doing useful
   work. One-second sampling locates pressure, not individual slow steps.
5. For representative slow and normal steps of matched batch size, capture a
   separate Simpler timeline. Compare host submission, first/last chip launch,
   final completion and next launch on the critical path. Align trace clocks
   and step IDs before correlating. Do not sum parallel chip times or use raw
   monotonic timestamps across P and D hosts.

### Choose one follow-up experiment

| Observation in matched trials | Hypothesis to test | Next controlled change |
|---|---|---|
| Masks unchanged, partial or conflicting | Treatment failed | Correct launch environment or PID mapping and recheck before scoring |
| D has gaps with few active requests, delayed KV arrivals | P or transfer limits demand | Hold binding fixed and sustain D backlog with long outputs |
| Host wait rises and launches slip together | Serving pool too small | Raise PYPTO_SERVING_WORKER_CORES one step within the same CPU budget, checking chip wait too |
| One chip consistently starts late with high runnable wait | Local contention or poor placement | Check siblings and other tasks, then test a verified PYPTO_SERVING_DEVICE_NUMA mapping with equal per-chip budgets |
| Chip wait increases after enlarging host pool | Chip cores are scarce | Reduce the worker reservation and repeat the same workload |
| Migrations fall but kernel time dominates and gaps stay small | CPU scheduling is off the critical path | Try lower concurrency or smaller batches, and retain off if no target workload benefits |
| Server cadence improves but client ITL does not | Reclaim, streaming or client bottleneck | Compare server completion and client chunk timestamps, isolate the client |
| Only profiled runs regress | Instrumentation overhead | Repeat without tracing and compare against baseline repeatability |

Use PYPTO_SERVING_DEVICE_NUMA for the explicit device mapping. Do not infer
locality from device ordinals. With a fixed budget every host-core increase
takes cores from chips. Record the actual resulting pools. Report the limiting
stage, supporting evidence, a competing explanation, one proposed change and
the observation that would disprove it. If traces are missing, identify the
missing measurement instead of assigning a cause.
