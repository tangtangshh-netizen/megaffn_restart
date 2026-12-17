#!/usr/bin/env bash
# Safe NPU cleanup for TP=1 opti experiments.
# Usage: cleanup_npu.sh [devices=6,7]
#
# Safety: this host shares 8 NPUs across containers. We only kill vLLM server
# processes owned by THIS container: match real argv (".../vllm serve ..." or
# a "vllm" executable with "serve"), never arbitrary shell command strings,
# never our own shell/ancestors. Descendant processes (EngineCore/API server)
# are collected via /proc PPID links and terminated together.
# If a target NPU is still occupied by a foreign process (not visible in this
# container), report and exit 1 without touching it.
set -uo pipefail

DEVICES="${1:-6,7}"
IFS=',' read -r -a DEV_ARR <<< "$DEVICES"

# Collect ancestor PIDs of this script (never kill them).
declare -A ANCESTORS=()
p=$$
while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
    ANCESTORS[$p]=1
    p=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null || echo "")
done
ANCESTORS[1]=1

find_our_vllm_roots() {
    local pid args
    for d in /proc/[0-9]*; do
        pid=${d#/proc/}
        [ -r "$d/cmdline" ] || continue
        [ -n "${ANCESTORS[$pid]:-}" ] && continue
        mapfile -d '' -t args < "$d/cmdline" 2>/dev/null || continue
        [ "${#args[@]}" -ge 2 ] || continue
        local a0 a1 a2
        a0=$(basename "${args[0]}")
        a1=$(basename "${args[1]}")
        a2="${args[2]:-}"
        # Case 1: python .../vllm serve ...
        if [ "$a1" = "vllm" ] && [ "$a2" = "serve" ]; then
            echo "$pid"
        # Case 2: direct /usr/local/bin/vllm serve ...
        elif [ "$a0" = "vllm" ] && [ "${args[1]:-}" = "serve" ]; then
            echo "$pid"
        fi
    done
}

collect_descendants() {
    local roots=("$@")
    local out=("${roots[@]}")
    declare -A seen=()
    for r in "${roots[@]}"; do seen[$r]=1; done
    local changed=1
    while [ "$changed" = "1" ]; do
        changed=0
        for d in /proc/[0-9]*; do
            pid=${d#/proc/}
            [ -n "${seen[$pid]:-}" ] && continue
            ppid=$(awk '{print $4}' "$d/stat" 2>/dev/null || echo "")
            if [ -n "${seen[$ppid]:-}" ]; then
                seen[$pid]=1
                out+=("$pid")
                changed=1
            fi
        done
    done
    printf '%s\n' "${out[@]}"
}

kill_our_vllm() {
    local sig="$1"
    mapfile -t roots < <(find_our_vllm_roots)
    if [ "${#roots[@]}" -eq 0 ]; then
        return 0
    fi
    mapfile -t all < <(collect_descendants "${roots[@]}")
    echo "[cleanup] sending $sig to container vllm pids: ${all[*]}"
    kill -"$sig" "${all[@]}" 2>/dev/null || true
}

clean_devices() {
    local busy=0
    for id in "${DEV_ARR[@]}"; do
        out="$(npu-smi info -t proc-mem -i "$id" 2>&1 | tail -n +2)"
        if ! echo "$out" | grep -q "No process in device"; then
            busy=1
            echo "[cleanup] NPU$id still occupied:"
            echo "$out"
        fi
    done
    return "$busy"
}

if clean_devices 0; then
    echo "[OK] NPU devices ${DEVICES} clean."
    exit 0
fi

kill_our_vllm TERM
sleep 5
if clean_devices 0; then
    echo "[OK] NPU devices ${DEVICES} clean after SIGTERM."
    exit 0
fi

kill_our_vllm KILL
for i in $(seq 1 20); do
    sleep 2
    if clean_devices 0; then
        echo "[OK] NPU devices ${DEVICES} clean after SIGKILL (${i} checks)."
        exit 0
    fi
done

echo "[ERR] Residual NPU processes on ${DEVICES} are not ours or did not exit; refusing to kill foreign processes." >&2
exit 1
