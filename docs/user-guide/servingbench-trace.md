# ServingBench tracing

Append `--servingbench-trace 100` to the existing command to keep the latest
100 terminal requests in an offline Perfetto trace. Leave all model, device, routing,
profiling and environment settings intact. Both CLIs reject negative counts.
Omitting the option or passing zero starts no snapshot threads and leaves
ServingBench and its original retention settings alone.

| Deployment | Where to add the option | What the snapshot measures |
| --- | --- | --- |
| [Offline generation](offline-inference.md) or [HTTP serving](online-serving.md) | `pypto-serving` | Engine outputs, scheduler batches and the per-request stages below |
| [PD](pd-disaggregation.md) with ServingBench | `pypto-serving-router` | One client request including admission and all retries, with P/D detail from the configured replicas |
| Individual PD node | `pypto-serving --pd-role prefill` or `decode` | Node-local attempts only. Only the Router knows which attempts belong together. |

For example, on an existing PD deployment with diagnostics enabled, run
`pypto-serving-router --replicas replicas.json --port 8000 --servingbench-trace 100`.
Keep `PYPTO_SERVING_PD_DIAG=1` wherever used by the original deployment.
The Router needs read access to each P/D node's existing diagnostic endpoint
for remote spans. The flag alone does not expose an HTTP endpoint. If the
nodes lack diagnostics, the Router can still show local timing and missing
stages. Keep the diagnostic network private. Use the service command for
single-node details behind a regular non-PD reverse proxy.

## Reading the trace

Open `servingbench-traces/<role>-<pid>-<run>/trace.json` under the process
working directory with Perfetto's trace viewer. The Chrome trace uses
microseconds, a synthetic process per request and tracks separated by
attempt, source, role, producer, rank and stage. The `request` slice of a
process lists the stage states and stage sums of that request in its
arguments. The original PID, when available, is in the event arguments.
The file is replaced atomically on change, normally within half a second
plus polling time. Reload to see late spans. Each startup gets its own
directory. Remove old runs according to local retention policy. Only
identifiers, stage metadata, timings, status and counts are exported.
Prompts, generated text, headers, error messages and token IDs are excluded.

Completed, failed and cancelled requests count toward N in terminal order.
The final binding identifies the logical request. A rejection before binding
gets an unbound label. Attempt IDs appear in the trace. Late rows enrich
retained requests without advancing the window. In PD the proxy provides
official TTFT and E2E when available. The request slice covers the local
lifecycle through response completion. TPOT averages observed output
intervals. A streamed output may contain multiple tokens. Non-streamed
generation may only expose a final output. Missing timing is listed in the
`missing` argument of the request slice and never filled in.
Single-node measurements are host observations, not NPU kernel timing.

The reader pairs producer monotonic and wall clocks. Synchronize host clocks
for cross-host interpretation. A receive before a known Router dispatch
is shifted forward and marked `clock_adjustment_ns`. Duration-only spans
use an estimated start. Never sum overlapping stages.

## Per-request stages

Each terminal request of the single role gets one Perfetto process named after
its request ID. The `stages` argument of its `request` slice lists every stage
with its state. Stage ids and sums follow
[`segments.json`](../../examples/pd/servingbench/segments.json).

| Stage | Source spans | Meaning |
| --- | --- | --- |
| `req_resolve` | `req_resolve` | Request start to tokenizer start |
| `tokenizer` | `tokenizer` | Prompt encoding |
| `add_request` | `add_request` | Scheduler admission, without hash |
| `hash` | `hash`, `schedule.hash` | Prefix hashing at admission and in schedule; the sum of both spans |
| `queue_time` | `schedule.queue_time` | Scheduler queue entry to the schedule call |
| `schedule` | `schedule` | One scheduler call, shared by the batch |
| `lookup`, `alloc` | `schedule.lookup`, `schedule.alloc` | Inside `schedule`, shared by the batch |
| `dispatch` | `schedule.dispatch` | Submit of a step to the start of its worker execution |
| `forward` | `forward` | Model execution, shared by the batch |
| `sampling` | `sampling` | Host sampling for this request |
| `detokenizer` | `detokenizer` | Text of the new tokens of one step |

`chat_template` exists for chat requests only and sits inside `req_resolve`.
`router`, `pd_prepare_wait`, `prepare`, `wait_for_kv` and `kv_handoff_wait`
belong to PD roles.

Every stage of a request ends in exactly one state.

- `measured`: time of this request alone.
- `shared`: one span for the whole batch. The part of the request cannot be
  separated, so the stage sum covers the whole batch.
- `nested`: contained in another stage and never added to it.
- `not executed`: cannot run on this path. The note gives the reason, such as
  a disabled prefix cache or a prompt without a full cacheable block.
- `missing`: expected on this path, but no span arrived. Its time is never
  shown as zero. The residual that contains it names it under `uncollected`.
- `residual`: time between two measured stages that no span covers. A residual
  is never reported as queue time. `queue_time` is always measured from the
  scheduler's own queue entry.
- `elapsed`: `first_output` and `output_interval`, which overlap other stages.

Each phase adds up without a gap: TTFT equals request-local, batch-shared and
residual time added together, and the same holds for the request lifetime.
The `<stage>_ms` arguments of the request slice sum every step of a stage,
including the decode steps. A missing stage keeps this identity true by
leaving its time inside the adjacent residual and naming it there.

In Perfetto, the tracks of a request are named `<stage> [<span>]`, every slice
carries a `stage` argument, residuals are grey slices with `after`, `before`
and `uncollected` arguments, and the `request` slice lists every stage state
and the sum of each stage. All spans of one source share a single wall-clock
anchor, because pairing the two clocks per row misplaced adjacent spans by up
to one clock tick.

## Verify the build

A build without the engine hooks cannot show these stages. Commit `e22ec1a`
exposes only `bind` and `output`, so its snapshots contain `first_output` and
the batch `schedule` spans only. Run this before a measurement:

```bash
python -m pypto_serving.observability.servingbench_trace --check
```

It prints the package location, a 12-digit build id, one hash for every traced
source file and every missing hook site. It exits with status 1 when a site
is absent. The `build` key of `trace.json` carries the same build id.

## Retest on one host

Run these from the repository root with the model, device and environment of
the original command. Keep the `PTO2_RING_*` variables and use `task-submit`
where the deployment requires it.

1. Run the build check and keep its output.

2. Raw text with several output tokens:

```bash
pypto-serving --model /path/to/model --platform a2a3 --device 0 --max-model-len 2048 \
  --prompt 'Huawei is' \
  --generate-config '{"max_new_tokens": 16}' \
  --servingbench-trace 8
```

   Expect `tokenizer`, `add_request`, `queue_time`, `schedule`, `dispatch`,
   `forward`, `sampling` and `detokenizer` for the request, an empty
   `missing` argument and one `output_interval` per further token.

3. Hash that runs. Repeat a prompt of at least two cache blocks with prefix
   caching enabled:

```bash
LONG="$(python -c "print('The quick brown fox jumps over the lazy dog. ' * 40)")"
pypto-serving --model /path/to/model --platform a2a3 --device 0 --max-model-len 2048 \
  --prompt "$LONG" --prompt "$LONG" \
  --generate-config '{"max_new_tokens": 8}' \
  --servingbench-trace 8
```

   Expect `hash` as a nested stage with a `hash_blocks` count of two or more.
   Repeat with `--no-enable-prefix-caching` and expect
   `hash (prefix cache disabled)` and `lookup (prefix cache disabled)`.

4. Queueing. Send several prompts in one offline run as in step 3, or start the
   HTTP server and send concurrent requests. Requests admitted earlier show a
   longer measured `queue_time`, and requests of one step share the same
   `schedule` and `forward` sums.

5. Evidence. Print the build id and the stage states of every request, and
   compare the build id with the check output:

```bash
python - <<'EOF'
import glob, json, os
path = max(glob.glob("servingbench-traces/*/trace.json"), key=os.path.getmtime)
data = json.load(open(path))
print("build", data["build"]["id"], "missing hook sites", data["build"]["missing"])
for event in data["traceEvents"]:
    if event.get("name") == "request":
        args = event["args"]
        print(args["request_id"], args["stages"], "uncollected:", args["uncollected"])
EOF
```

A request whose `uncollected` is not empty names the stage that was not
collected.

## Limits and shutdown

Producers offer immutable bytes or private metadata to a bounded queue.
A slow writer can lose detail. The queue holds 512 records, the projection
holds 65,536 request-span entries, at most 4,096 per attempt, and each
terminal retains its last 16 attempt IDs and total attempt count. Terminal
metadata uses O(N) space. The `dropped` key of `trace.json` counts detected
drops and gaps, and the `missing` argument of each request slice names its
missing fields. Upstream losses before observation may be undetectable.
Snapshots are best effort. On ordinary exit or either PD signal exit path,
the writer has up to two seconds to finish local queued work. Unpolled
remote records, undelivered worker IPC and in-flight requests can be absent.
Keep tracing off for baseline performance measurements.

## Compatibility and upgrades

This integration targets `fork/dsv4-a3-diag-affinity` at `cc043e5`, which
contains `fedd3b6` via `6ac2306`. At verification `origin/main` was
`6d2e45a`. The branches diverged at `23ee286` with 201 main-only and 38
development-only commits. Main lacks the full PD instrumentation. Before
porting, verify that the target contains the following contracts.

1. `pd_diag_transport` receives worker IPC and API v2 rows into the original
   24 MiB ring. The local tap runs after append outside the lock. Remote
   readers use independent `GET /pd_diag/v1/lines` run, after and max_bytes
   parameters. Preserve the sequence, pypto and JSON columns, first, head,
   last, overwritten and run headers, and HTTP 409 on run change.
2. Keep the three instances and segment definitions under
   `examples/pd/servingbench/`. The unmodified `tools/pd_diag_fetcher.py`
   adapts ServingBench v4.2. Check batch membership, step IDs, request_steps,
   decode_step, proxy timing, request_summary and late closure on upgrades.
3. `tools/pd_ingest.py` reads `/pd_diag/v1/docs` after the greatest stored
   request/status sequence. Preserve v2 request documents, v1 status
   documents and `tools/pd_schema.sql`. Check the overview, prefill and
   decode Grafana boards against the existing ClickHouse database.
4. Check ASGI streaming, Router binding creation on each retry, engine
   output delivery, worker queue setup and the explicit PD exit flush.

Run from the repository root with the PD test dependencies installed.

```bash
export SERVINGBENCH_ROOT=/absolute/path/to/ServingBench
python -m pytest -q tests/unit/serving/test_servingbench_trace.py tests/unit/serving/test_pd_diag.py tests/unit/pd/test_coordination.py
```

The optional integration cases use real HTTP, synthetic v2 producers,
the upstream fetcher, collector, spool, docs handler and original ingest
round. They substitute the ClickHouse client and, on Windows, the Linux
file lock. Without SERVINGBENCH_ROOT these cases skip. For a release,
also run the original fetcher daemon, ClickHouse and Grafana with actual
P/D traffic and compare both flag states. No snapshot is an ingest input.
