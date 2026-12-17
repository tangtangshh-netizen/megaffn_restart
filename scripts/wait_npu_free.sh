#!/usr/bin/env bash
# Wait until a list of NPU devices (default 6,7) report "No process in device."
# Poll every 15s, max 120 min.
set -uo pipefail
DEVICES="${1:-6,7}"
MAX_TRIES="${2:-480}"
IFS=',' read -r -a DEV_ARR <<< "$DEVICES"
for i in $(seq 1 "$MAX_TRIES"); do
  ok=1
  for id in "${DEV_ARR[@]}"; do
    if ! npu-smi info -t proc-mem -i "$id" 2>/dev/null | grep -q "No process"; then
      ok=0
    fi
  done
  if [ "$ok" = 1 ]; then
    echo "NPU${DEVICES} FREE at $(date -Iseconds)"
    exit 0
  fi
  sleep 15
done
echo "TIMEOUT waiting for NPU${DEVICES} at $(date -Iseconds)"
exit 1
