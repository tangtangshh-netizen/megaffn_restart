# Qwen3.8-27B 关键信息获取指南（TP=1，非低精量化优化）

日期：2026-12-16
适用约束：`TP=1`，不改变任何层量化精度（含 `lm_head` 保持 BF16），单池部署不做异构 PD 分离
核心优化目标：低并发 PC90 TPOT，长上下文（64K 与 128K）TTFT
总耗时预计：约 40 到 60 分钟（按第 0 步到第 5 步顺序执行，第 1 步纯 CPU 仅需 2 分钟）

本文档用于指导你在远程服务器上采集制定 P0/P1 实施任务书所需的全部事实数据。所有命令将产物统一落盘到 `$OUT`，最后仅需回传几份 KB 级文本与 CSV 汇总文件。

---

## 0. 环境与硬件基线锁死（必做）

历史 12-14 测试表明，8 张 `Ascend950PR_957c` 存在显存和带宽分档（`NPU4/5` 为 126.1 GiB 快卡，`NPU1/6` 为 110.3 GiB，`NPU0/2/3/7` 为 81.6 GiB 慢卡），且残留进程会导致 81.6 GiB 卡启动或 warmup OOM。执行前必须锁死同一档位卡并做空卡校验。

### 0.1 初始化输出目录与环境变量

```bash
export PROJECT_ROOT=/home/s00910136/megaffn_opti
export OUT="$PROJECT_ROOT/diag_tp1_20261216"
mkdir -p "$OUT"/{src,decode_prof,prefill_prof,mtp_sweep,logs}

source "$PROJECT_ROOT/native_QMAQ_C1a/scripts/env.sh"
# 统一模型路径（若与 env.sh 不同请显式覆盖）
export MODEL_PATH="${MODEL_PATH:-/mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master}"

# 优先选用 126.1 GiB 同档位卡对（例如 NPU4 与 NPU5）
export CARD_A=4
export CARD_B=5
export PORT=9098
# 126.1 GiB 卡用 0.90；若被迫使用 81.6 GiB 卡，务必改为 0.84
export GPU_MEM_UTIL=0.90
```

### 0.2 记录硬件分档并确认目标卡完全空闲

```bash
{
  echo "=== date ==="; date -Iseconds
  echo "=== npu-smi info ==="; npu-smi info
  for id in "$CARD_A" "$CARD_B"; do
    echo "=== proc-mem NPU$id ==="
    npu-smi info -t proc-mem -i "$id"
    echo "=== memory NPU$id ==="
    npu-smi info -t memory -i "$id"
  done
  echo "=== CANN & python versions ==="
  cat "$CANN_HOME/ascend_toolkit_install.info" 2>/dev/null || ls -d /usr/local/Ascend/cann-*
  python3 -c "import torch, torch_npu, vllm, vllm_ascend; print(torch.__version__, torch_npu.__version__, vllm.__version__, vllm_ascend.__file__)"
} | tee "$OUT/00_hw_env.txt"
```

**通过条件（不满足禁止进入下一步）**：
1. `CARD_A` 和 `CARD_B` 的 HBM 总容量完全相同；
2. 两张卡的 `proc-mem` 均无残留 vLLM 进程；
3. 若端口被占，先检查 `ss -ltn | grep ":$PORT "` 并更换空闲端口。

### 0.3 定义每次换配置前的清理函数

把下面函数载入当前 shell，在每次重启 vLLM 前执行 `clean_vllm`：

```bash
clean_vllm() {
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 5
  for id in "$CARD_A" "$CARD_B"; do
    npu-smi info -t proc-mem -i "$id" | grep -i -E "vllm|python" && {
      echo "[WARN] NPU$id still busy, waiting 15s..."
      sleep 15
    } || true
  done
  rm -rf /root/.cache/vllm/torch_compile_cache
}
```

---

## 1. 远端 `vllm` 与 `vllm-ascend` 关键源码抓取（纯 CPU，2 分钟）

此步不占用 NPU，用于精确确认以下 4 个问题：
1. 352 次/step `Slice` 的精确代码行号，以及 `Qwen3_5GatedDeltaNet` 到底调了 `fla_npu` 还是 CANN 原生算子；
2. `Qwen3_5Attention` 的 `QuantFlashAttn`、QKV/RoPE/KV-cache 写入与 Split-KV 参数配置；
3. `qwen3_5_mtp` proposer 的 draft 循环与 `lm_head` 调用位置（用于设计 Draft FR-Spec 词表裁剪与早停）；
4. Mamba/GDN prefix caching 的 `2048` 块对齐粒度来源，以及 `AddRMSNormDynamicMXQuantPattern` 为什么漏掉了 48 层 GDN 输入。

执行以下脚本生成 `$OUT/src/01_vllm_source_dump.txt`：

```bash
python3 - <<'PY' > "$OUT/src/01_vllm_source_dump.txt"
import glob, inspect, os, re, vllm, vllm_ascend

roots = [os.path.dirname(vllm.__file__), os.path.dirname(vllm_ascend.__file__)]
print("VLLM_ROOT:", roots[0])
print("VLLM_ASCEND_ROOT:", roots[1])

def find_files(patterns):
    hits = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(dirpath, fn)
                if any(p in full.lower() for p in patterns):
                    hits.append(full)
    return sorted(set(hits))

print("\n=== 1. Qwen3.5 / Qwen3Next / MTP model files ===")
model_files = find_files(["qwen3_5", "qwen3_next", "gated_delta", "gdn", "mtp"])
for f in model_files:
    print(" ", f)

def grep_files(regex, sub_roots=roots, max_hits=80):
    rx = re.compile(regex)
    cnt = 0
    for root in sub_roots:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(dirpath, fn)
                try:
                    with open(full, encoding="utf-8", errors="replace") as fh:
                        for idx, line in enumerate(fh, 1):
                            if rx.search(line):
                                print(f"  {full}:{idx}: {line.rstrip()}")
                                cnt += 1
                                if cnt >= max_hits:
                                    print("  ... [truncated]")
                                    return
                except Exception:
                    pass

print("\n=== 2. AddRMSNormDynamicMXQuant / fusion pass references ===")
grep_files(r"AddRMSNormDynamicMXQuant|add_rms_norm_dynamic_mx_quant|swiglu_mx_quant")

print("\n=== 3. GDN / fla_npu / causal_conv1d / recurrent_gated_delta references ===")
grep_files(r"fla_npu|gated_delta_rule|causal_conv1d|chunk_gated_delta|recurrent_gated_delta")

print("\n=== 4. Mamba / GDN prefix cache alignment (2048 / block_size / mamba_block) ===")
grep_files(r"mamba_block|mamba_page|align.*prefix|prefix.*mamba|2048")

print("\n=== 5. Dump key classes & forward methods ===")
targets = [
    ("vllm.model_executor.models.qwen3_5", None),
    ("vllm.model_executor.models.qwen3_next", None),
    ("vllm.model_executor.models.qwen3_5_mtp", None),
    ("vllm_ascend.spec_decode.eagle_proposer", None),
    ("vllm_ascend.spec_decode.mtp_proposer", None),
]
import importlib
for mod_name, _ in targets:
    try:
        mod = importlib.import_module(mod_name)
        print(f"\n--- MODULE {mod_name} ({mod.__file__}) ---")
        with open(mod.__file__, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        print(f"Total lines: {len(lines)}")
        for idx, line in enumerate(lines, 1):
            if re.match(r"^(class |    def forward|    def propose|    def compute_logits)", line):
                print(f"  L{idx}: {line.rstrip()}")
    except Exception as e:
        print(f"\n--- MODULE {mod_name}: {type(e).__name__}: {e} ---")
PY
wc -l "$OUT/src/01_vllm_source_dump.txt"
```

根据上面打印出的真实文件路径，把下面 4 个核心源文件完整复制到 `$OUT/src/`（若路径不同请按 `01_vllm_source_dump.txt` 里的实际路径替换）：

```bash
# 示例：把检索到的 qwen3_5 / qwen3_next / mtp / fusion_pass 原文件拷入 $OUT/src/
python3 - <<'PY'
import os, shutil, vllm, vllm_ascend
out_dir = os.path.join(os.environ["OUT"], "src")
keywords = ("qwen3_5", "qwen3_next", "mtp_proposer", "fusion_pass", "add_rms_norm", "mamba_utils", "gdn")
for root in (os.path.dirname(vllm.__file__), os.path.dirname(vllm_ascend.__file__)):
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith(".py") and any(k in fn.lower() for k in keywords):
                src = os.path.join(dp, fn)
                tag = "vllm" if root == os.path.dirname(vllm.__file__) else "vllm_ascend"
                rel = os.path.relpath(src, root).replace("/", "__")
                dst = os.path.join(out_dir, f"{tag}__{rel}")
                shutil.copy2(src, dst)
                print("copied:", dst)
PY
```

**验收检查**：确认 `$OUT/src/` 中已包含 `Qwen3_5` 线性注意力（GDN）、全注意力、`qwen3_5_mtp` 和融合 pass 的 `.py` 文件。

---

## 2. 64K 与 128K PC90 Decode 归因（拆清 `6 ms` 墙钟差值、`QuantFlashAttn` 与小算子）

此步回答两个关键问题：
1. `prof_official_m4` 的 `35.4 ms` 核跨度到 64K PC90 `41.5 ms` 墙钟 ITL 之间多出的 `~6 ms/step`，到底来自 **64K `QuantFlashAttn` KV 读**、**`DP=2` 跨卡同步**，还是 **Host CPU 调度空泡**；
2. `QuantFlashAttn` 在 `batch=1, num_kv_heads=4, seq=64K/128K` 下究竟用了几个 AIC 核（`Block Num`）。

### 2.1 创建通用 `op_summary` 全算子汇总脚本（先建工具）

保存为 `$OUT/summarize_full_op_summary.py`：

```bash
cat <<'PY' > "$OUT/summarize_full_op_summary.py"
#!/usr/bin/env python3
"""Summarize Top-N ops, step counts, kernel sum vs wall span from msprof op_summary_*.csv."""
import argparse, collections, csv, glob, os, re


def parse_m(shapes: str) -> int:
    m = re.match(r'"?\s*(\d+)', shapes or "")
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_root")
    ap.add_argument("--top", type=int, default=35)
    ap.add_argument("--phase", choices=("all", "decode", "prefill"), default="all")
    ap.add_argument("--max-decode-m", type=int, default=256)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.trace_root, "**", "op_summary_*.csv"), recursive=True))
    if not files:
        raise SystemExit(f"No op_summary_*.csv under {args.trace_root}")

    for path in files:
        agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])  # cnt, dur, blk, mte2_w, mac_w
        m_hist = collections.Counter()
        min_start, max_end, total_dur_us = None, None, 0.0
        qmm1_cnt = 0

        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                op = (row.get("OP Type") or "").strip()
                shapes = (row.get("Input Shapes") or "").strip('"')
                m = parse_m(shapes)
                dur = float(row.get("Task Duration(us)") or 0.0)
                start = float(row.get("Task Start Time(us)") or 0.0)
                blk = float(row.get("Block Num") or 0.0)
                mte2 = float(row.get("aic_mte2_ratio") or 0.0)
                mac = float(row.get("aic_mac_ratio") or 0.0)

                if op in ("QuantBatchMatmulV3", "QuantMatmulActivationQuant"):
                    m_hist[m] += 1

                if args.phase == "decode" and m >= args.max_decode_m:
                    continue
                if args.phase == "prefill" and m < args.max_decode_m:
                    continue

                if start > 0:
                    min_start = start if min_start is None else min(min_start, start)
                    max_end = (start + dur) if max_end is None else max(max_end, start + dur)
                total_dur_us += dur

                # Normalize QMM1 count (65 layers per decode step with MTP)
                if op in ("QuantBatchMatmulV3", "QuantMatmulActivationQuant") and "34816" in shapes and m > 1:
                    qmm1_cnt += 1

                rec = agg[(op, shapes)]
                rec[0] += 1
                rec[1] += dur
                rec[2] += blk
                rec[3] += mte2 * dur
                rec[4] += mac * dur

        steps = qmm1_cnt / 65.0 if qmm1_cnt >= 65 else 0.0
        wall_ms = (max_end - min_start) / 1000.0 if (min_start is not None and max_end is not None) else 0.0
        kern_ms = total_dur_us / 1000.0
        gap_ms = max(wall_ms - kern_ms, 0.0)

        print(f"\n=== {path} (phase={args.phase}) ===")
        print(f"QMM M histogram: {dict(sorted(m_hist.items()))}")
        print(f"Est steps (QMM1/65): {steps:.2f} | Kernel sum: {kern_ms:.2f} ms | Wall span: {wall_ms:.2f} ms | Gap: {gap_ms:.2f} ms ({(gap_ms/wall_ms*100 if wall_ms>0 else 0):.1f}%)")
        if steps > 0:
            print(f"Per-step: kernel={kern_ms/steps:.2f} ms | wall={wall_ms/steps:.2f} ms | gap={gap_ms/steps:.2f} ms")

        hdr = f"{'OP Type':30s} {'Cnt':>6s} {'Cnt/st':>6s} {'Mean(us)':>9s} {'ms/step':>8s} {'Share%':>6s} {'Blk':>5s} {'MTE2':>5s} {'MAC':>5s}  Shapes"
        print(hdr)
        rows_out = []
        for (op, shapes), (cnt, dur_s, blk_s, mte2_w, mac_w) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:args.top]:
            mean_us = dur_s / cnt
            ms_step = (dur_s / 1000.0 / steps) if steps > 0 else (dur_s / 1000.0)
            cnt_step = (cnt / steps) if steps > 0 else float(cnt)
            share = (dur_s / total_dur_us * 100.0) if total_dur_us > 0 else 0.0
            blk_avg = blk_s / cnt
            mte2_avg = mte2_w / dur_s if dur_s > 0 else 0.0
            mac_avg = mac_w / dur_s if dur_s > 0 else 0.0
            print(f"{op:30s} {cnt:6d} {cnt_step:6.1f} {mean_us:9.2f} {ms_step:8.3f} {share:6.2f} {blk_avg:5.1f} {mte2_avg:5.2f} {mac_avg:5.2f}  {shapes[:80]}")
            rows_out.append([op, cnt, round(cnt_step, 2), round(mean_us, 2), round(ms_step, 3), round(share, 2), round(blk_avg, 1), round(mte2_avg, 3), round(mac_avg, 3), shapes])

        if args.out_csv:
            with open(args.out_csv, "w", newline="", encoding="utf-8") as ofh:
                w = csv.writer(ofh)
                w.writerow(["op_type", "count", "count_per_step", "mean_us", "ms_per_step", "share_pct", "block_num", "aic_mte2", "aic_mac", "input_shapes"])
                w.writerows(rows_out)


if __name__ == "__main__":
    main()
PY
chmod +x "$OUT/summarize_full_op_summary.py"
```

### 2.2 剥离 `DP=2` 同步开销（无 Profiler 纯净测速，5 分钟）

在固定同档位卡（`CARD_A` 与 `CARD_B`）上，使用现有 64K PC90 场景（关闭 profiler），分别测 **单卡 `DP=1, batch=1`（30 prompts）** 和 **双卡 `DP=2, batch=2`（60 prompts）**：

1. **先跑 `DP=1, batch=1`（每卡 1 并发，无 DP 同步）**：
   - 执行 `clean_vllm`。
   - 启动服务：`ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE=$CARD_A DP=1 TP=1 PREFIX_CACHING=1 MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION=$GPU_MEM_UTIL PORT=$PORT CLEAR_CACHE=1 bash native_QMAQ_C1a/bench/prod_server.sh > "$OUT/logs/dp1_64k_pc90_server.log" 2>&1 &`
   - 用你现有的 PC90 客户端脚本跑 30 条 64K/1K（`batch=1`, warmup 同 PC90 口径），保存汇总到 `$OUT/02a_dp1_vs_dp2_itl.txt`。
2. **再跑 `DP=2, batch=2`（每卡同样 1 并发，打开 DP=2）**：
   - 执行 `clean_vllm`。
   - 启动服务：`ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE="$CARD_A,$CARD_B" DP=2 TP=1 PREFIX_CACHING=1 MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION=$GPU_MEM_UTIL PORT=$PORT CLEAR_CACHE=1 bash native_QMAQ_C1a/bench/prod_server.sh > "$OUT/logs/dp2_64k_pc90_server.log" 2>&1 &`
   - 跑 60 条 64K/1K（`batch=2`），记录 `ITL`、`TPOT`、`TTFT` 与实际前缀命中率，追加到 `$OUT/02a_dp1_vs_dp2_itl.txt`。

**判读**：若 `DP=2` 比 `DP=1` 的 `ITL` 多出 `>= 1.5 ms`，则 `DP=2` 跨卡协调或一卡 prefill 拖住另一卡 decode 是明确瓶颈。

### 2.3 抓取 64K 与 128K Decode-Only Profiling（单卡 `DP=1, batch=1`，干净无噪声）

说明：`profile_qmaq_smallm.sh` 内部固定 `PREFIX_CACHING=0`，这对纯 decode 阶段的 `QuantFlashAttn`（64K/128K KV 长度）、`GDN`、`Slice` 与 `lm_head` 算子耗时没有影响；设置 `BATCH=1 NPROMPTS=1` 可确保单条 64K/128K 请求进入 decode 后立刻在 1024 token 生成窗口（>10 s）内完成 5 s 纯 decode 采样，不混入第二条请求的 prefill。

```bash
# 1. 64K decode-only (DP=1, batch=1, MTP3 -> M=4 main / M=1 draft)
clean_vllm
ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE="$CARD_A" DP=1 \
  MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION="$GPU_MEM_UTIL" \
  BATCH=1 NPROMPTS=1 DATASET="$PROJECT_ROOT/native_QMAQ_C1a/out/longctx/data/gsm8k_64k_1k_500.jsonl" \
  PORT="$PORT" OUTDIR="$OUT/decode_prof/64k_m4" CLEAR_CACHE=1 \
  bash "$PROJECT_ROOT/native_QMAQ_C1a/bench/profile_qmaq_smallm.sh"

# 2. 128K decode-only (DP=1, batch=1, MTP3)
clean_vllm
ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE="$CARD_A" DP=1 \
  MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION="$GPU_MEM_UTIL" \
  BATCH=1 NPROMPTS=1 DATASET="$PROJECT_ROOT/native_QMAQ_C1a/out/longctx/data/gsm8k_128k_1k_250.jsonl" \
  PORT="$PORT" OUTDIR="$OUT/decode_prof/128k_m4" CLEAR_CACHE=0 \
  bash "$PROJECT_ROOT/native_QMAQ_C1a/bench/profile_qmaq_smallm.sh"

# 导出并生成 Top-35 汇总表
for case in 64k_m4 128k_m4; do
  for P in "$OUT/decode_prof/$case"/traces/rank0_*/PROF_*; do
    msprof --export=on --output="$P" --summary-format=csv
  done
  python3 "$OUT/summarize_full_op_summary.py" "$OUT/decode_prof/$case/traces" \
    --phase decode --top 35 --out-csv "$OUT/02b_decode_${case}_top35.csv" \
    | tee "$OUT/02b_decode_${case}_top35.txt"
done
```

**验收检查**：
1. 输出中 `QMM M histogram` 不包含 `>= 1024` 的 prefill 行（否则说明窗口开早了，把等待时间拉长后重采）；
2. 表格中能明确看到 `QuantFlashAttn` 的 `Block Num`（确认是否只有 4 核或已 Split-KV 到 28 核）、`RecurrentGatedDeltaRule`、`CausalConv1d`、`MatMulV3`（`lm_head`）、`Slice` 和 `Gap (ms/step)`。

---

## 3. 64K 与 128K Prefill（及 PC90 Suffix）TTFT 拆解与 `fla_npu` OOM 捕获

此步用于给 **长上下文 TTFT** 建立精确占比账本（`FFN` vs `48 层 GDN chunk prefill` vs `16 层 QuantFlashAttn` vs `框架开销`），并保存 `fla_npu` OOM 的原始调用栈。

### 3.1 抓取干净的 Prefill-Only Trace（64K 全量 prefill 与 64K PC90 `6.4K` suffix prefill）

使用单卡 `CARD_A`、`ROUTE1=0` 启动带 `PROFILER_DIR` 的服务：

```bash
clean_vllm
ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE="$CARD_A" DP=1 TP=1 PREFIX_CACHING=1 \
  MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION="$GPU_MEM_UTIL" \
  PORT="$PORT" PROFILER_DIR="$OUT/prefill_prof/64k_prefill/traces" CLEAR_CACHE=1 \
  bash "$PROJECT_ROOT/native_QMAQ_C1a/bench/prod_server.sh" \
  > "$OUT/logs/prefill_64k_server.log" 2>&1 &
SRV_PID=$!

# 等待 /health 就绪
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 3; done

# 先发 1 条短请求做热身（避免冷启动杂项混入）
curl -sf "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8","prompt":"hello","max_tokens":4,"temperature":0}' >/dev/null

# 开启 profiling，发 1 条 64K prompt（max_tokens=1，纯 prefill），结束后立即 stop_profile
curl -sf -X POST "http://127.0.0.1:$PORT/start_profile"
python3 - <<'PY'
import json, os, time, urllib.request
ds = os.path.join(os.environ["PROJECT_ROOT"], "native_QMAQ_C1a/out/longctx/data/gsm8k_64k_1k_500.jsonl")
with open(ds, encoding="utf-8") as f:
    prompt = json.loads(f.readline())["question"]
req = urllib.request.Request(
    f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions",
    data=json.dumps({
        "model": "qwen3.8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1, "temperature": 0.0, "stream": False
    }).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=300) as resp:
    body = json.loads(resp.read().decode())
print(f"64K prefill wall={time.perf_counter()-t0:.3f}s usage={body.get('usage')}")
PY
curl -sf -X POST "http://127.0.0.1:$PORT/stop_profile"
sleep 15
kill "$SRV_PID" 2>/dev/null || true

# 导出并汇总 prefill Top-35
for P in "$OUT/prefill_prof/64k_prefill"/traces/rank0_*/PROF_*; do
  msprof --export=on --output="$P" --summary-format=csv
done
python3 "$OUT/summarize_full_op_summary.py" "$OUT/prefill_prof/64k_prefill/traces" \
  --phase prefill --top 35 --out-csv "$OUT/03a_prefill_64k_top35.csv" \
  | tee "$OUT/03a_prefill_64k_top35.txt"
```

- [ ] 用同样流程（仅替换数据集为 128K，或先预热 59K/118K 公共前缀后再对 1 条 64K/128K PC90 suffix 请求 `max_tokens=1` 开 `start_profile`）抓一次 **128K PC90 suffix prefill**，保存汇总到 `$OUT/03b_prefill_128k_pc90_suffix_top35.txt`。
- [ ] 把你 12-14 在 64K PC90 `c1a_1` 上触发 `fla_npu GDN kernel: aoti_torch_empty_strided` 失败的原始 server log 报错段落（前后各 40 行）提取到 `$OUT/03c_fla_gdn_oom_traceback.txt`。

---

## 4. MTP 步数扫点（`K=1..5`）与 Draft `lm_head` FR-Spec 单算子验证

此步直接定量评估 **路径 1（PC90 TPOT 最大杠杆）** 的真实端到端与单算子收益。

### 4.1 MTP 步数扫点（无 Profiler 纯净测速，固定 `CARD_A` 单卡）

**注意**：`prod_server.sh` 硬编码了 `num_speculative_tokens: 3`，且默认 `cudagraph_capture_sizes` 不含 `2, 3, 5, 6`。扫点时必须直接调用 `vllm serve` 并把 `[1,2,3,4,5,6,8,12,16,24,32,48,64,128]` 写入 `cudagraph_capture_sizes`，避免 `K=1,2,4,5` 因图 padding 到 4 或 8 而失真。

```bash
# 仅演示服务启动命令；每档 K 跑完后用你的 64K PC90 与 128K PC90 客户端（batch=1, 30 prompts）记录指标
for K in 1 2 3 4 5; do
  clean_vllm
  echo "=== Starting MTP K=$K on NPU$CARD_A ==="
  ASCEND_RT_VISIBLE_DEVICES="$CARD_A" \
  PYTORCH_NPU_ALLOC_CONF="expandable_segments:True" \
  TASK_QUEUE_ENABLE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_FASTOKENS=1 \
  FFN_ROUTE1_ENABLE=0 FFN_SCHEME_A_ENABLE=0 \
  vllm serve "$MODEL_PATH" \
    --served-model-name qwen3.8 \
    --host 0.0.0.0 --port "$PORT" \
    --data-parallel-size 1 --tensor-parallel-size 1 \
    --kv-cache-dtype mxfp8 --enable-prefix-caching \
    --max-model-len 153600 --max-num-batched-tokens 16384 --max-num-seqs 32 \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code --dtype bfloat16 --quantization ascend \
    --speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":$K}" \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32,48,64,128],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --async-scheduling \
    --additional-config '{"enable_cpu_binding":true,"weight_nz_mode":2}' \
    > "$OUT/logs/mtp_k${K}_server.log" 2>&1 &
  SRV_PID=$!

  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 3; done
  # TODO: 此处替换为你的 64K PC90 与 128K PC90 测试调用（batch=1，各 30 prompts，记录 Output/TTFT/TPOT/ITL）
  # 从 server.log 提取平均接受率与平均接受长度：
  grep -i -E "acceptance|spec_decode|draft" "$OUT/logs/mtp_k${K}_server.log" | tail -n 20 > "$OUT/mtp_sweep/k${K}_accept.txt"
  kill "$SRV_PID" 2>/dev/null || true
done
```

将 5 档结果整理进 `$OUT/04a_mtp_sweep.csv`（列：`case, K, hit_rate, output_tps, ttft_avg_ms, tpot_avg_ms, itl_avg_ms, mean_accept_rate, mean_accept_len`）。

### 4.2 Draft `lm_head` FR-Spec 单算子冷 L2 耗时验证（30 秒，无量化改动）

验证在真实 `CARD_A` 上把 draft 侧 BF16 `lm_head` 词表从 `248320` 裁剪到 `65536` 或 `32768` 时的真实加速比（使用 2 份交替权重或刷 L2 缓冲防止 L2 命中假象）：

```bash
python3 - <<'PY' | tee "$OUT/04b_lm_head_frspec_bench.txt"
import os, torch, torch_npu

dev = f"npu:{os.environ['CARD_A']}"
torch.npu.set_device(dev)
H = 5120
# 160 MB flush buffer (> 112 MB L2) to guarantee cold-L2 HBM measurement
flush_buf = torch.zeros((160 * 1024 * 1024 // 2,), dtype=torch.bfloat16, device=dev)

for V in (248320, 65536, 32768, 16384):
    w = torch.randn((V, H), dtype=torch.bfloat16, device=dev)
    for M in (1, 4):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            _ = torch.nn.functional.linear(x, w)
        torch.npu.synchronize()

        times_us = []
        for _ in range(25):
            flush_buf.add_(1.0)
            torch.npu.synchronize()
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            _ = torch.nn.functional.linear(x, w)
            e.record()
            torch.npu.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0)
        times_us.sort()
        med = times_us[len(times_us) // 2]
        bw_tbs = (V * H * 2.0) / (med * 1e-6) / 1e12
        print(f"V={V:6d} M={M} | cold-L2 median={med:7.1f} us ({med/1000:.3f} ms) | eff_BW={bw_tbs:.2f} TB/s | 3x_draft={3*med/1000:.3f} ms")
    del w
    torch.npu.empty_cache()
PY
```

---

## 5. 回传文件清单与自检

执行完毕后，运行下面命令核对所有轻量结果文件（不需要回传数 GB 的原始 `PROF_*` 目录）：

```bash
ls -lh \
  "$OUT/00_hw_env.txt" \
  "$OUT/src/01_vllm_source_dump.txt" \
  "$OUT/02a_dp1_vs_dp2_itl.txt" \
  "$OUT/02b_decode_64k_m4_top35.txt" \
  "$OUT/02b_decode_128k_m4_top35.txt" \
  "$OUT/03a_prefill_64k_top35.txt" \
  "$OUT/03b_prefill_128k_pc90_suffix_top35.txt" \
  "$OUT/03c_fla_gdn_oom_traceback.txt" \
  "$OUT/04a_mtp_sweep.csv" \
  "$OUT/04b_lm_head_frspec_bench.txt"

# 打包全部文本/CSV/源码片段（通常 < 500 KB）
tar -czf "$PROJECT_ROOT/diag_tp1_20261216_bundle.tar.gz" \
  -C "$OUT" \
  00_hw_env.txt src \
  02a_dp1_vs_dp2_itl.txt 02b_decode_*.txt 02b_decode_*.csv \
  03a_prefill_*.txt 03a_prefill_*.csv 03b_prefill_*.txt 03c_fla_gdn_oom_traceback.txt \
  04a_mtp_sweep.csv 04b_lm_head_frspec_bench.txt 2>/dev/null || true
ls -lh "$PROJECT_ROOT/diag_tp1_20261216_bundle.tar.gz"
```

### 回传前 5 项快速自检

- [ ] `00_hw_env.txt` 确认所选两张卡 HBM 档位一致且采集前无残留进程。
- [ ] `02b_decode_64k_m4_top35.txt` 与 `128k` 的 `QMM M histogram` 中没有 `>= 1024` prefill 混入，且包含 `QuantFlashAttn` 的 `Block Num`。
- [ ] `03a_prefill_64k_top35.txt` 与 `03b_prefill_128k_pc90_suffix_top35.txt` 均显示 `>= 4096` prefill 行。
- [ ] `04a_mtp_sweep.csv` 已记录 `K=1..5` 的接受率、平均接受长度、ITL 与 TPOT，且 `cudagraph_capture_sizes` 包含 `1,2,3,4,5,6`。
- [ ] `src/` 已包含 `Qwen3_5` GDN、Attention、`qwen3_5_mtp` 和融合 pass 的 `.py` 源码。
