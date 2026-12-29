#!/bin/bash
# Pod-side device checks at the pinned stack (pypto 315c7572 / simpler dc6cb311 / PTOAS 0.80) on die 0.
# Launch detached:
#   nohup setsid bash ~/v41-preval/pod_device_checks.sh > ~/v41-preval/logs/device_checks.log 2>&1 < /dev/null &
set -u
: "${V41_WORKSPACE:?set the shared workspace path}"
H=$HOME/v41-preval
source "$V41_WORKSPACE/pypto_serving_deploy/env_npu.sh" >/dev/null 2>&1
export PYTHONPATH=$H/pypto_runtime_315c:$H/pypto-lib:$PYTHONPATH
export PYPTO_LIB_ROOT=$H/pypto-lib
export PTOAS_ROOT=$H/ptoas_venv_080
export PYPTO_CACHE_DIR=$H/pypto_cache_315c
export ASCEND_PROCESS_LOG_PATH=$H/out/ascend-logs-pinned
mkdir -p $ASCEND_PROCESS_LOG_PATH $H/out/pinned
cd $H/pypto-lib
FILTER='Warning|LD_PRELOAD|NPUCachingAllocator|STRACE'

echo "=== [0] ISA root $(date) ==="
timeout 1200 $PY -c "from simpler_setup.pto_isa import ensure_pto_isa_root; print('ISA_ROOT', ensure_pto_isa_root(verbose=True))" 2>&1 | grep -vE "$FILTER" | tail -6
echo "isa_rc=${PIPESTATUS[0]}"

echo "=== [1] gate.py validation $(date) ==="
T0=$(date +%s)
timeout 1500 $PY models/deepseek_v4_1_flash_w8a8/gate.py -p a2a3 -d 0 --report $H/out/pinned/gate_validation.json 2>&1 | grep -vE "$FILTER" | tail -20
echo "gate_rc=${PIPESTATUS[0]} elapsed=$(( $(date +%s) - T0 ))s"
cat $H/out/pinned/gate_validation.json 2>/dev/null

echo "=== [2] engram.py validation $(date) ==="
T0=$(date +%s)
timeout 1500 $PY models/deepseek_v4_1_flash_w8a8/engram.py -p a2a3 -d 0 --mode all --tokens 33 --report $H/out/pinned/engram_validation.json 2>&1 | grep -vE "$FILTER" | tail -20
echo "engram_rc=${PIPESTATUS[0]} elapsed=$(( $(date +%s) - T0 ))s"
cat $H/out/pinned/engram_validation.json 2>/dev/null

echo "=== [3] gate_bias_probe $(date) ==="
T0=$(date +%s)
timeout 1500 $PY $H/scripts/v41_visual/gate_bias_probe.py --pypto-lib $H/pypto-lib --device 0 --out-dir $H/out/pinned/bias_probe 2>&1 | grep -vE "$FILTER" | tail -25
echo "probe_rc=${PIPESTATUS[0]} elapsed=$(( $(date +%s) - T0 ))s"
cat $H/out/pinned/bias_probe/gate_bias_probe.json 2>/dev/null | head -60

echo "=== [4] device log files ==="
find $ASCEND_PROCESS_LOG_PATH -type f | wc -l
echo "DEVICE_CHECKS_DONE $(date)"
