#!/bin/bash
# Dev-env driver for the cannlab Pod-side stages. Every Pod call goes through
# `remote_tool.sh exec --no-sync` (never a sync, never a direct IP connection).
#
# Usage (on the dev env, after ship_to_devenv.ps1):
#   bash $V41_WORKSPACE/v41-preval/ship/resume_cannlab.sh [env|smoke|stack|launch-checks|poll|cleanup|shutdown|all]
# Long stages (stack, launch-checks) start detached under ~/v41-preval and are followed with `poll`.
set -u
: "${DEVENV_API_BASE:?set the dev environment API base}"
export DEVENV_API_BASE
: "${V41_WORKSPACE:?set the shared workspace path}"
[[ $V41_WORKSPACE =~ ^/[a-zA-Z0-9._/-]+$ ]] || { echo "Invalid workspace path" >&2; exit 2; }
SHIP=$V41_WORKSPACE/v41-preval/ship
CANNLAB=$SHIP/cannlab
STAGE=${1:-all}

run() {
  echo "=== stage $1 $(date '+%F %T') ==="
  time remote_tool.sh exec --no-sync --command "export V41_WORKSPACE=$V41_WORKSPACE; $2" 2>&1 | tail -"${TAIL:-80}"
}

extract='H=$HOME/v41-preval; mkdir -p $H/logs $H/out; cd $H; [ -d $H/pypto-lib ] || tar xzf $V41_WORKSPACE/v41-preval/ship/pypto-lib.tar.gz; tar xzf $V41_WORKSPACE/v41-preval/ship/v41_visual.tgz'
pinned='source $V41_WORKSPACE/pypto_serving_deploy/env_npu.sh >/dev/null 2>&1; export PYTHONPATH=$H/pypto_runtime_315c:$H/pypto-lib:$PYTHONPATH; export PYPTO_LIB_ROOT=$H/pypto-lib; export PTOAS_ROOT=$H/ptoas_venv_080; export PYPTO_CACHE_DIR=$H/pypto_cache_315c'
detached() {  # $1 = script name under $CANNLAB, $2 = log name
  local b64
  b64=$(base64 -w0 "$CANNLAB/$1")
  run "$1" "$extract; echo $b64 | base64 -d > \$H/$1; bash -n \$H/$1 && echo 'syntax ok'; nohup setsid bash \$H/$1 > \$H/logs/$2 2>&1 < /dev/null & sleep 4; echo launched $1; ps -eo pid,etimes,args | grep \"[b]ash \$H/$1\" | cut -c1-100"
}

poll() {
  run poll 'H=$HOME/v41-preval; ps -eo pid,etimes,args --no-headers | grep -E "^ *[0-9]+ +[0-9]+ bash /home/developer/v41-preval" | cut -c1-120; for f in stack_build pypto_install device_checks; do echo "--- $f ---"; tail -n 12 $H/logs/$f.log 2>/dev/null | cut -c1-200; done'
}

cleanup() {
  local b64
  b64=$(base64 -w0 "$CANNLAB/pod_release.sh")
  TAIL=120 run cleanup "$extract; echo $b64 | base64 -d > \$H/pod_release.sh; bash \$H/pod_release.sh"
}

for s in $STAGE; do
  case "$s" in
    env)          TAIL=40 run env "$extract; $pinned; \$PY \$H/scripts/v41_visual/env_check.py --out-dir \$H/out/env --repo \$H --pypto-lib \$H/pypto-lib --expect-devices 2 --device-probe 2>&1 | grep -E '^\|' | cut -c1-160" ;;
    smoke)        run smoke "$extract; source $V41_WORKSPACE/pypto_serving_deploy/env_npu.sh >/dev/null 2>&1; cd \$H/pypto-lib; export ASCEND_PROCESS_LOG_PATH=\$H/out/ascend-logs-hello; mkdir -p \$ASCEND_PROCESS_LOG_PATH; \$PY examples/beginner/hello_world.py -p a2a3 -d 0 2>&1 | grep -E 'RUN\]' | tail -3; echo log_files=\$(find \$ASCEND_PROCESS_LOG_PATH -type f | wc -l)" ;;
    stack)        detached pod_stack_build.sh stack_build.log; detached pod_pypto_install.sh pypto_install.log ;;
    launch-checks) detached pod_device_checks.sh device_checks.log ;;
    poll)         poll ;;
    cleanup)      cleanup ;;
    shutdown)     echo "=== stage shutdown $(date '+%F %T') ==="; remote_tool.sh shutdown 2>&1 | tail -5; grep -E "NPU_PHASE|TIMESTAMP" ~/npu_info.cache ;;
    all)          for s2 in env smoke stack launch-checks poll cleanup shutdown; do bash "$0" "$s2"; done ;;
    *)            echo "unknown stage: $s" >&2; exit 2 ;;
  esac
done
