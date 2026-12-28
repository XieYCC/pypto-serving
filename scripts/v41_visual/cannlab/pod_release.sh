#!/bin/bash
# Pod-side: evidence from my logs, then terminate every job of mine under ~/v41-preval and show the NPU table.
set -u
H=$HOME/v41-preval
echo "=== $(date) EVIDENCE FROM MY LOGS ==="
echo "--- stack_build.log (PTOAS + build status lines) ---"
grep -E "PTOAS|cp312|cp310|SHA256|digest|NATIVE_BINARIES|build_rc|pypto_install_rc|BUILD_STATUS|Successfully built|Successfully installed|IMPORTS_OK|No module|bytes\)|matches" $H/logs/stack_build.log | head -30
echo "--- pypto_install.log tail ---"; tail -6 $H/logs/pypto_install.log 2>/dev/null
echo "--- target contents ---"; ls $H/pypto_runtime_315c 2>/dev/null | tr '\n' ' '; echo
echo "=== MY PROCESSES BEFORE ==="
ps -eo pid,args --no-headers | grep -E "v41-preval" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | cut -c1-150
echo "=== KILL ==="
for PID in $(ps -eo pid,args --no-headers | grep -E "v41-preval" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | awk '{print $1}'); do
  kill -TERM $PID 2>/dev/null && echo "TERM $PID $(ps -o args= -p $PID 2>/dev/null | cut -c1-90)"
done
for PID in $(ps -eo pid,args --no-headers | grep -E "pypto_build_venv" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | awk '{print $1}'); do
  CWD=$(readlink /proc/$PID/cwd 2>/dev/null)
  case "$CWD" in /home/developer/v41-preval*) kill -TERM $PID 2>/dev/null && echo "TERM $PID cwd=$CWD";; *) echo "skip $PID cwd=$CWD";; esac
done
sleep 3
for PID in $(ps -eo pid,args --no-headers | grep -E "v41-preval" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | awk '{print $1}'); do kill -KILL $PID 2>/dev/null && echo "KILL $PID"; done
for PID in $(ps -eo pid,args --no-headers | grep -E "pypto_build_venv" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | awk '{print $1}'); do
  CWD=$(readlink /proc/$PID/cwd 2>/dev/null)
  case "$CWD" in /home/developer/v41-preval*) kill -KILL $PID 2>/dev/null && echo "KILL $PID";; esac
done
sleep 2
echo "=== MY PROCESSES AFTER (expect none) ==="
ps -eo pid,args --no-headers | grep -E "v41-preval" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | cut -c1-150
for PID in $(ps -eo pid,args --no-headers | grep -E "pypto_build_venv" | grep -vE "bash -c |sshd:|ps -eo|grep |pod_release\.sh" | awk '{print $1}'); do
  CWD=$(readlink /proc/$PID/cwd 2>/dev/null); case "$CWD" in /home/developer/v41-preval*) echo "LEFT $PID $CWD";; esac
done
echo "count=$(for PID in $(ps -eo pid,args --no-headers | grep -E 'v41-preval|pypto_build_venv' | grep -vE 'bash -c |sshd:|ps -eo|grep ' | awk '{print $1}'); do CWD=$(readlink /proc/$PID/cwd 2>/dev/null); case "$CWD" in /home/developer/v41-preval*) echo $PID;; esac; done | wc -l)"
echo "=== NPU-SMI PROCESS TABLE ==="
npu-smi info 2>&1 | sed -n '/NPU   Name/,/Hugepages/p;/Process id/,$p'
echo "=== DONE RELEASE ==="
