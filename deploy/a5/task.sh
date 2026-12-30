#!/usr/bin/env bash
# Ascend drivers may hold all eight NPUs until the owning PID namespace exits.
# Keep the container filesystem and drop only a verified idle task.
set -euo pipefail
cd "$(dirname "$0")/../../.."
case ${2:-} in
    deepinfer) task=di950serve; peer=di950vllm ;;
    vllm) task=di950vllm; peer=di950serve ;;
    *) echo 'Use task.sh {release|resume} {deepinfer|vllm}' >&2; exit 2 ;;
esac
state() { ctr -n deepinfer tasks ls | awk -v task="$1" '$1==task {print $2,$3}'; }
case ${1:-} in
  release)
    read -r pid status <<<"$(state "$task")"
    [[ $status == RUNNING && $pid =~ ^[0-9]+$ ]] || { echo "No running $task in deepinfer" >&2; exit 2; }
    python3 - "$task" "$pid" <<'PY'
import os
from pathlib import Path
import select
import signal
import subprocess
import sys

task, pid = sys.argv[1:]
fd = os.pidfd_open(int(pid))
p = Path("/proc") / pid
if not os.path.samefile(p / "root/di", Path.cwd()) or (p / "cmdline").read_bytes().rstrip(b"\0") != b"sleep\0infinity":
    raise SystemExit("Task identity or project mount differs")
members = subprocess.check_output(["ctr", "-n", "deepinfer", "tasks", "ps", task], text=True).splitlines()[1:]
if [row.split()[0] for row in members if row.strip()] != [pid]:
    raise SystemExit("Still busy. Drain the service and wait for all jobs first")
poll = select.poll()
poll.register(fd, select.POLLIN)
signal.pidfd_send_signal(fd, signal.SIGKILL)
if not poll.poll(15000):
    raise SystemExit("Container init has not yet exited")
PY
    for _ in {1..25}; do
        [[ $(state "$task") == "$pid STOPPED" ]] && break
        sleep 1
    done
    [[ $(state "$task") == "$pid STOPPED" ]] || exit 1
    ctr -n deepinfer tasks delete "$task" ;;
  resume)
    [[ -z $(state "$task") && $(state "$peer") != *RUNNING ]] || {
        echo "Release the peer first and check task state" >&2; exit 1; }
    ctr -n deepinfer containers info "$task" | python3 -c '
import json, pathlib, sys
info = json.load(sys.stdin)
spec = info.get("Spec", info.get("spec", {}))
assert any(m.get("destination") == "/di" and pathlib.Path(m["source"]).samefile(pathlib.Path.cwd()) for m in spec["mounts"]), "Wrong mount"
assert spec["process"]["args"] == ["/bin/bash", "-c", "exec sleep infinity"], "Unexpected init"'
    ctr -n deepinfer tasks start --detach "$task" </dev/null ;;
  *) echo 'Use task.sh {release|resume} {deepinfer|vllm}' >&2; exit 2 ;;
esac
ctr -n deepinfer tasks ls

