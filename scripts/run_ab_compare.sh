#!/usr/bin/env bash
# Official vs Opti AISBench comparison on 64K PC90 and 128K PC90 (DP1, batch=1, 30p).
# Usage: bash tp1_opti/scripts/run_ab_compare.sh [device=6] [arms="official opti"]
set -uo pipefail

REPO=/home/s00910136/megaffn_opti
OUT="$REPO/tp1_opti"
PORT="${PORT:-9098}"
DEVICE="${1:-6}"
ARMS="${2:-official opti}"
PLUGIN="$REPO/benchmark/plugins/prefix_cache"
RAW="$OUT/reports/raw"
LOGD="$OUT/logs"
mkdir -p "$RAW" "$LOGD"

SC64="$REPO/diag_tp1_20261216/configs/scenario_b1_64k_30.json"
SC128="$REPO/diag_tp1_20261216/configs/scenario_b1_128k_30.json"

collect_results() {
    local arm="$1" case="$2" sc="$3"
    local scen_dir work_dir analysis ais_csv ais_json
    scen_dir=$(python3 -c "import json;print(json.load(open('$sc'))['run']['output_dir'])")
    work_dir=$(python3 -c "import json;print(json.load(open('$sc'))['aisbench']['work_dir'])")
    analysis=$(ls -t "$(dirname "$scen_dir")"/prefix_cache_*/result/*.analysis.json 2>/dev/null | head -1 || true)
    ais_csv=$(ls -t "$work_dir"/*/performances/*/*.csv 2>/dev/null | head -1 || true)
    ais_json=$(ls -t "$work_dir"/*/performances/*/*.json 2>/dev/null | head -1 || true)
    [ -n "$analysis" ] && cp -f "$analysis" "$RAW/${arm}_${case}_analysis.json"
    [ -n "$ais_csv" ] && cp -f "$ais_csv" "$RAW/${arm}_${case}_ais.csv"
    [ -n "$ais_json" ] && cp -f "$ais_json" "$RAW/${arm}_${case}_ais.json"
    echo "[ab] $arm/$case collected analysis=${analysis##*/} csv=${ais_csv##*/}"
}

for ARM in $ARMS; do
    SLOG="$LOGD/server_${ARM}.log"
    echo "=== [ab] Starting $ARM on NPU$DEVICE at $(date -Iseconds) ==="
    setsid env ARM="$ARM" DEVICE="$DEVICE" DP=1 PORT="$PORT" CLEAR_CACHE=1 \
        bash "$OUT/scripts/server_tp1_opti.sh" > "$SLOG" 2>&1 &
    SPID=$!
    echo "$SPID" > "$LOGD/server_${ARM}.pid"
    cleanup() {
        if [ -n "${SPID:-}" ] && kill -0 "$SPID" 2>/dev/null; then
            kill -TERM -- "-$SPID" 2>/dev/null || true
            for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
            kill -KILL -- "-$SPID" 2>/dev/null || true
        fi
        # Robust fallback: kill this container's own vllm serve process tree.
        bash "$OUT/common/cleanup_npu.sh" "$DEVICE" >/dev/null 2>&1 || true
    }
    trap cleanup EXIT

    READY=0
    for i in $(seq 1 300); do
        if curl -sf -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then READY=1; break; fi
        if ! kill -0 "$SPID" 2>/dev/null; then
            echo "[ab][ERROR] $ARM server exited; tail:" >&2
            tail -100 "$SLOG" >&2
            exit 1
        fi
        sleep 2
    done
    if [ "$READY" != 1 ]; then
        echo "[ab][ERROR] $ARM health timeout" >&2; tail -100 "$SLOG" >&2; exit 1
    fi
    echo "[ab] $ARM health OK at $(date -Iseconds)"
    grep -E "\[FR-SPEC\]|\[GDN-FAST-FRONT\]|Mamba cache mode|Setting attention block size|kv lcm block sizes" "$SLOG" | tail -10 || true

    for CASE in 64k 128k; do
        if [ "$CASE" = "64k" ]; then SC="$SC64"; else SC="$SC128"; fi
        curl -sf -X POST "http://127.0.0.1:${PORT}/reset_prefix_cache" -o /dev/null || true
        sleep 1
        RLOG="$LOGD/pcrun_${ARM}_${CASE}.log"
        echo "[ab] $ARM/$CASE run start $(date -Iseconds)"
        set +e
        PYTHONPATH="$PLUGIN" python3 -m ais_bench_prefix_cache.cli run --scenario "$SC" > "$RLOG" 2>&1
        RC=$?
        set -e
        echo "[ab] $ARM/$CASE rc=$RC at $(date -Iseconds)"
        collect_results "$ARM" "$CASE" "$SC"
    done
    # T=0 greedy correctness check (official vs opti must be token-identical).
    python3 "$OUT/scripts/run_correctness_check.py" --base-url "http://127.0.0.1:${PORT}" \
        --out "$RAW/${ARM}_correctness.json" > "$LOGD/correctness_${ARM}.log" 2>&1 || true
    echo "=== [ab] Stopping $ARM at $(date -Iseconds) ==="
    cleanup
    trap - EXIT
    sleep 3
done
echo "[ab] ALL DONE at $(date -Iseconds)"
