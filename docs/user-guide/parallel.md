# Parallelism and Scaling

PyPTO Serving supports replica and overlapped placement. The model executor selects its supported mode and validates the requested topology. Single-device serving remains the default where the model supports it.

## Replica Placement

In replica placement, data parallelism creates independent serving replicas. Each replica owns one tensor-parallel device group, so `dp * tp` device IDs are needed. Qwen uses this mode:

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --backend npu \
  --platform a2a3 \
  --devices 0,1 \
  --dp 2 \
  --tp 1 \
  --max-model-len 512 \
  --port 8899
```

The server routes requests across replicas using `least_pending_tokens`.

## Offline Generate Runs

Offline generation uses `pypto-serving --prompt`, the same engine as HTTP serving. For one tensor-parallel worker group:

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --prompt 'Huawei is' \
  --platform a2a3 \
  --devices 0,1 \
  --tp 2 \
  --max-model-len 512 \
  --generate-config '{"max_new_tokens": 16}'
```

Repeat `--prompt` to schedule multiple prompts. In replica placement, `--devices`, `--tp`, and `--dp` behave as they do in serving: prompts are routed across replicas with the same least-pending-tokens policy.

## Overlapped Placement

In overlapped placement, parallel axes can share physical ranks within one model worker group. The required device count and supported `--dp`, `--ep`, and `--tp` values are model-specific. For example, DeepSeek V4 MTP reuses eight ranks for attention DP and MoE EP. See its [model guide](../models/deepseek-v4/mtp.md#8-device-dpep-serving) for the complete command and constraints.

## Host CPU affinity for local A2/A3 workers

Set `PYPTO_SERVING_CPU_BINDING=preview` before starting the usual Linux server or offline command.
This runs model initialization and checks the proposed PID and CPU pools without changing affinity.
Restart with `apply` to bind, or `off` (default) to disable. Check the startup log for
`CPU binding checked`, the number of changed threads, and any skipped or aborted bindings.
Verify `Cpus_allowed_list` in `/proc/<pid>/task/<tid>/status` during inference.

The engine selects one allowed logical CPU per physical core, orders cores by NUMA node and CPU ID,
and divides them among all configured device IDs in sorted order. This gives disjoint pools inside
one engine. Use separate launch cpusets for independent engines. Global slicing cannot guarantee
device locality. To use a verified mapping, set `PYPTO_SERVING_DEVICE_NUMA` to a JSON object keyed
by Serving device ID, for example `'{"0":0,"1":1}'` for a two-device job on those nodes.

Each replica takes one core per chip (at least two when available) from its largest pools for
the Serving Worker, L3 scheduler and optional Sub Workers. Override the total per replica with
`PYPTO_SERVING_WORKER_CORES`. Each chip keeps at least one core. With 64 physical cores and one
eight-device replica, the default gives the worker eight cores and each chip seven.
The frontend retains its original affinity and may share these cores.

Binding happens once after model initialization, before async decode threads start. It covers
existing threads of the worker and its local Simpler chip and sub processes. New threads normally
inherit their creator's mask. Existing restrictions are respected. There is no page migration,
IRQ adjustment or background rebinding. Unsupported L3 layouts or conflicting masks produce a
warning. On failure the worker attempts to restore its changes and continues serving.
