#!/bin/bash
# Dev-env side driver: runs one Pod-side script through remote_tool.sh with --no-sync (never rsync).
# Usage (on the dev env):  bash run_pod.sh <pod-side-script.sh>
export DEVENV_API_BASE=https://dev.gitcode.com/api/v1/proxy
SCRIPT=${1:?pod-side script path}
PROBE="$(cat "$SCRIPT")"
time remote_tool.sh exec --no-sync --command "$PROBE" 2>&1 | tail -${TAIL:-400}
