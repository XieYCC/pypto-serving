---
name: pypto-serving-affinity
description: Configure and verify native coarse-grained CPU affinity on Linux Ascend A2/A3 for PyPTO Serving, Simpler chip processes and sub workers. Use for CPU binding, NUMA mapping, preview, rollback or diagnosing skipped bindings before a benchmark.
---

# Bind a local PyPTO Serving job

Use the same server executable, interpreter, device allocation, model command and
PTO2_RING_* environment as the working baseline. Keep the benchmark client on
separate physical cores. Run the checks inside the server's job and PID namespace.
For task-submit, pass exports inside the submitted command or job script.

## 1. Check the deployed build and CPU budget

```bash
command -v pypto-serving
python -c 'from pypto_serving.serving import cpu_binding as b; print(b.__file__)'
lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
npu-smi info -m
npu-smi info -t topo
```

Confirm the deployed async_engine.py calls plan_bindings and serving_worker.py
calls bind_worker. A checkout of the branch alone can miss uncommitted files.
If absent, report the missing build before claiming any CPU comparison.
Use platform a2a3 or a3, a local L3 runner and Linux sched affinity support.
Keep independent services in disjoint launch cpusets. Disable competing binders.

## 2. Start with default slicing

In the server shell set the mode **before** each fresh service start. First keep
an off baseline if measuring performance. Skip that run if already collected
with the same build and CPU budget. Save one combined stdout/stderr log per run.

```bash
unset PYPTO_SERVING_WORKER_CORES PYPTO_SERVING_DEVICE_NUMA
export PYPTO_SERVING_CPU_BINDING=off
# Run the original server command, warm up, measure, then stop this test instance.
```

```bash
export PYPTO_SERVING_CPU_BINDING=preview
# Restart the original command with output redirected to preview.log.
# Once the model is ready, inspect the log from a second shell.
grep -E 'CPU binding|Cannot restore CPU' preview.log
```

Preview loads the model and checks existing masks without changing them. Expect
one pid/pool line and one checked summary per replica, with changed 0.
Check each device and pool against topology. The planner keeps one allowed
logical CPU per physical core, sorts by node and CPU, then splits across sorted
device IDs configured in this engine. Global slicing does not promise locality.

The worker takes up to max(2, devices in this replica) cores from the largest
chip pools, leaving at least one per chip. With 64 allowed physical cores,
one overlapped DP8 EP8 replica gets 8 host cores and 7 per chip. Count replicas
from actual placement, not the DP flag. Sub processes share the host pool.
The frontend retains its original mask. No IRQ or memory migration is performed.

## 3. Apply and prove placement

Stop the preview instance. Keep the same launch budget and overrides.

```bash
export PYPTO_SERVING_CPU_BINDING=apply
# Restart the original server command, redirecting stdout and stderr to apply.log.
```

Wait for readiness. In a second shell, from the repository root, run this
read-only check after warmup and again while requests are in flight. For
one eight-chip replica use the following command. Adjust the counts for other
layouts, e.g. four replicas of two chips use --replicas 4 --chips 8.

```bash
python .agents/skills/pypto-serving-affinity/scripts/verify.py apply.log --replicas 1 --chips 8
```

The check uses each worker's logged PID list and current /proc thread masks.
Chip entries precede optional Sub entries and the worker is last. PID ordering
alone cannot identify devices. Cross-check the device plan in the engine log.
Narrower existing masks are valid. Later threads normally inherit affinity.
There is no continuous rebinding. Do not accept partial, unchanged or failed runs.
After a passed check, use $pypto-serving-bench for paired runs. Report the mode,
CPU budget, device order, log paths, worker/chip counts and verification results.

## 4. Tune or roll back

Change one variable per experiment and repeat preview. These are examples only.

```bash
# Total host cores per replica. Leave at least one core per chip.
export PYPTO_SERVING_WORKER_CORES=12
# Only for a job with exactly devices 0 and 1 verified on nodes 0 and 1.
export PYPTO_SERVING_DEVICE_NUMA='{"0":0,"1":1}'
```

Supply exactly the configured Serving device IDs and integer NUMA nodes. Reconcile
visibility remapping with npu-smi before using an explicit map. If uncertain,
leave the map unset. The planner splits each mapped node independently.

- Missing logs: check the deployed code, server environment and INFO logging.
- CPU binding skipped: check mode, platform, CPU budget, sysfs and mapping.
- CPU binding aborted: inspect the traceback, direct child PIDs, Simpler
  compatibility, permissions and conflicting thread masks. Rollback is best effort.
- A failed check invalidates the run. Preserve logs and fix the cause before retrying.

To restore normal scheduling, stop the test server and restart the original
command with the following environment. A shell export cannot unbind a live process.

```bash
unset PYPTO_SERVING_WORKER_CORES PYPTO_SERVING_DEVICE_NUMA
export PYPTO_SERVING_CPU_BINDING=off
```
