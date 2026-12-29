#!/bin/bash
# Dev-env side driver: runs one Pod-side script through remote_tool.sh with --no-sync (never rsync).
# Usage (on the dev env):  bash run_pod.sh <pod-side-script.sh>
: "${DEVENV_API_BASE:?set the dev environment API base}"
export DEVENV_API_BASE
: "${V41_WORKSPACE:?set the shared workspace path}"
[[ $V41_WORKSPACE =~ ^/[a-zA-Z0-9._/-]+$ ]] || { echo "Invalid workspace path" >&2; exit 2; }
SCRIPT=${1:?pod-side script path}
PROBE="export V41_WORKSPACE=$V41_WORKSPACE; $(cat "$SCRIPT")"
time remote_tool.sh exec --no-sync --command "$PROBE" 2>&1 | tail -${TAIL:-400}
