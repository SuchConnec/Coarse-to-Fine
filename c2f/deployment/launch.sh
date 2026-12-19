#!/usr/bin/env bash
set -euo pipefail
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py="${PYTHON:-python3}"
root="${DATA_ROOT:-/var/tmp/$USER/coarse-to-fine/datasets/repaired640_v03}"
gate="${GATE_DIR:-/var/tmp/$USER/coarse-to-fine/sample_gate_v02}"
"$py" -c 'import numpy,scipy,matplotlib; print("Scientific Python: OK")'
mkdir -p "$root"
root=$(cd -- "$root" && pwd)
if [ -f "$root/STOP_REQUESTED" ]; then
  echo "STOP_REQUESTED exists. Inspect status/failures before explicit resume." >&2; exit 2
fi
nohup "$py" -u "$package/code/batch_manager.py" --root "$root" --gate-dir "$gate" --workers 4 "$@" \
  >> "$root/host.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$root/launcher_pid.txt"
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then tail -n 30 "$root/host.log"; exit 1; fi
printf 'PID: %s\nDATA_ROOT: %s\nGATE_DIR: %s\n' "$pid" "$root" "$gate"
printf 'Status: DATA_ROOT="%s" bash "%s/status.sh"\n' "$root" "$package"
printf 'Log: tail -n 30 "%s/host.log"\n' "$root"
printf 'Safe stop: DATA_ROOT="%s" bash "%s/stop.sh"\n' "$root" "$package"
