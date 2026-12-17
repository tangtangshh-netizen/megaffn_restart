#!/usr/bin/env bash
# Launch official/opti Qwen3.8-27B TP=1 server for AISBench comparison.
# Usage:
#   ARM=official|opti DEVICE=6 DP=1 PORT=9098 SPEC_K=3 CLEAR_CACHE=1 \
#     bash tp1_opti/scripts/server_tp1_opti.sh
set -euo pipefail

REPO=/home/s00910136/megaffn_opti
HERE="$REPO/native_QMAQ_C1a/bench"
# shellcheck disable=SC1091
source "$REPO/native_QMAQ_C1a/scripts/env.sh"

ARM="${ARM:-official}"
DEVICE="${DEVICE:-6}"
DP="${DP:-1}"
TP=1
PORT="${PORT:-9098}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-153600}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
CLEAR_CACHE="${CLEAR_CACHE:-1}"
PROFILER_DIR="${PROFILER_DIR:-}"
FRSPEC_VOCAB="${FRSPEC_VOCAB:-$REPO/tp1_opti/pr1_frspec/vocab/frspec_vocab_32768.pt}"

case "$ARM" in
  official)
    SPEC_K="${SPEC_K:-3}"
    export VLLM_MTP_FRSPEC_VOCAB_PATH=""
    export VLLM_ASCEND_GDN_FAST_FRONT=0
    ;;
  opti)
    SPEC_K="${SPEC_K:-5}"
    export VLLM_MTP_FRSPEC_VOCAB_PATH="$FRSPEC_VOCAB"
    export VLLM_ASCEND_GDN_FAST_FRONT=1
    ;;
  *)
    echo "[server] unknown ARM=$ARM" >&2; exit 1 ;;
esac

if [ "$CLEAR_CACHE" = "1" ]; then
    rm -rf /root/.cache/vllm/torch_compile_cache
fi

export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export TASK_QUEUE_ENABLE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS="${VLLM_USE_FASTOKENS:-0}"
export VLLM_SERVER_DEV_MODE=1
export FFN_ROUTE1_ENABLE=0
export FFN_SCHEME_A_ENABLE=0
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$REPO/build/torch_extensions}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

echo "performance" | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1 || true
sysctl -w vm.swappiness=0 >/dev/null 2>&1 || true
sysctl -w kernel.numa_balancing=0 >/dev/null 2>&1 || true

profiler_arg=()
if [ -n "$PROFILER_DIR" ]; then
    mkdir -p "$PROFILER_DIR"
    profiler_arg+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILER_DIR\"}")
fi

echo "[server] ARM=$ARM DEVICE=$DEVICE DP=$DP PORT=$PORT SPEC_K=$SPEC_K"
echo "[server] VLLM_MTP_FRSPEC_VOCAB_PATH=${VLLM_MTP_FRSPEC_VOCAB_PATH:-<unset>}"
echo "[server] VLLM_ASCEND_GDN_FAST_FRONT=$VLLM_ASCEND_GDN_FAST_FRONT VLLM_USE_FASTOKENS=$VLLM_USE_FASTOKENS"

exec vllm serve "$MODEL_PATH" \
    --served-model-name qwen3.8 \
    --host 0.0.0.0 --port "$PORT" \
    --data-parallel-size "$DP" --tensor-parallel-size "$TP" \
    --kv-cache-dtype mxfp8 --enable-prefix-caching \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --trust-remote-code \
    --allowed-local-media-path / \
    --mm-processor-cache-gb 3 \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-type shm \
    --dtype bfloat16 \
    --quantization ascend \
    ${profiler_arg[@]+"${profiler_arg[@]}"} \
    --speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":$SPEC_K}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32,48,64,128]}' \
    --async-scheduling \
    --additional-config '{"enable_cpu_binding":true,"weight_nz_mode":2}'
