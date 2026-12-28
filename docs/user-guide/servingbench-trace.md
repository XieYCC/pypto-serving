# ServingBench tracing

Append `--servingbench-trace 100` to the existing command to keep the latest
100 terminal requests in offline snapshots. Leave all model, device, routing,
profiling and environment settings intact. Both CLIs reject negative counts.
Omitting the option or passing zero starts no snapshot threads and leaves
ServingBench and its original retention settings alone.

| Deployment | Where to add the option | What the snapshot measures |
| --- | --- | --- |
| [Offline generation](offline-inference.md) or [HTTP serving](online-serving.md) | `pypto-serving` | Engine outputs, scheduler batches and request lifetime |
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

## Reading the files

Open `servingbench-traces/<role>-<pid>-<run>/index.html` under the process
working directory. Expand a row for stage durations and request-local steps.
Open the adjacent `trace.json` with Perfetto's trace viewer. The Chrome trace
uses microseconds, a synthetic process per request and tracks separated by
attempt, source, role, producer, rank and stage. The original PID, when
available, is in the event arguments. Each file is replaced atomically on
change, normally within half a second plus polling and rendering time.
The two files can momentarily represent successive generations. Reload to
see late spans. Each startup gets its own directory. Remove old runs
according to local retention policy. Only identifiers, stage metadata,
timings, status and counts are exported. Prompts, generated text, headers,
error messages and token IDs are excluded.

Completed, failed and cancelled requests count toward N in terminal order.
The final binding identifies the logical request. A rejection before binding
gets an unbound label. Attempt IDs appear in the trace. Late rows enrich
retained requests without advancing the window. In PD the proxy provides
official TTFT and E2E when available. The request slice covers the local
lifecycle through response completion. TPOT averages observed output
intervals. A streamed output may contain multiple tokens. Non-streamed
generation may only expose a final output. Missing timing is left blank.
Single-node measurements are host observations, not NPU kernel timing.

The reader pairs producer monotonic and wall clocks. Synchronize host clocks
for cross-host interpretation. A receive before a known Router dispatch
is shifted forward and marked `clock_adjustment_ns`. Duration-only spans
use an estimated start. Never sum overlapping stages.

## Limits and shutdown

Producers offer immutable bytes or private metadata to a bounded queue.
A slow writer can lose detail. The queue holds 512 records, the projection
holds 65,536 request-span entries, at most 4,096 per attempt, and each
terminal retains its last 16 attempt IDs and total attempt count. Terminal
metadata uses O(N) space. The dashboard shows detected drops, gaps and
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
