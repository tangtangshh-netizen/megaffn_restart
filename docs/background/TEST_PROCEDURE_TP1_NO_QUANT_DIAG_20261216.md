# TP=1 非低精量化诊断测试流程（本机适配版保存）

日期：2026-12-16
状态：**按用户要求暂停执行；已完成第 0/1 步与 4.2 单算子基准，其余需要 NPU 的步骤待 NPU 空闲后执行。**

> 原始指南：`GUIDE_TP1_NO_QUANT_DIAG_20261216.md`
> 本文件记录**本机实际环境差异**、**已完成产物**和**待执行步骤的准确命令**，
> 所有路径均已按本机（`/home/s00910136/megaffn_opti`）适配。

---

## 0. 本机环境与与指南的差异（必读）

| 项 | 指南假设（另一台机器） | 本机实际 |
|---|---|---|
| NPU | Ascend950PR 957c，分 126.1/110.3/81.6 GiB 三档 | **Ascend950DT，8 卡对称，每卡 98304 MiB (96 GiB)**；`CARD_A=4, CARD_B=5`（对称无需挑卡） |
| Python | 3.11/3.12 旧环境 | Python 3.11.6 |
| vLLM | 0.30.0 | **0.34.0**（`/usr/local/lib64/python3.11/site-packages/vllm`） |
| vllm-ascend | 0.30.0 | **0.19.1rc2.dev4364+gd610a1b53.d20261215**，editable 指向 `/home/tmp/qsa-src-1215b/vllm_ascend` |
| vllm_ascend_C | — | 原树只有 `cpython-312` 扩展；已为 Python 3.11 编译并放入 `/home/tmp/qsa-src-1215b/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so`（构建目录 `/home/s00910136/megaffn_opti/build_vllm_ascend_C_py311`） |
| QMAQ vendor | `$CANN_HOME/opp/vendors/custom_qmaq_native_nn` | 本机不存在；本诊断全程 `ROUTE1=0 FFN_SCHEME_A_ENABLE=0`（官方 FFN），不需要 QMAQ vendor |
| `VLLM_USE_FASTOKENS` | prod_server.sh 固定 `=1` | 本机未安装 `fastokens`；使用 `tools/prod_server_local.sh`（已改为 `=0`，并在 ROUTE1=0 时跳过 QMAQ vendor 检查/set_vendor_env） |
| 模型 | `/mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master` | 同路径，30 GB，64 层（48 linear_attention + 16 full_attention），vocab 248320 |
| CANN | 9.2.1 | `/usr/local/Ascend/cann-9.2.1` |
| 源码差异 | `vllm_ascend.spec_decode.*`、`QuantFlashAttn`、`AddRMSNormDynamicMXQuantPattern` 等旧布局 | 新布局：`vllm_ascend/worker/v2/spec_decode/*`、C8-MXFP QFA (`attention_c8_mxfp.py` 的 `quant_flash_attn`)；详见 `01_vllm_source_findings.md` |

**危险操作提醒**：本机与其他容器共享 8 张 NPU。**不要使用指南里的 `pkill -f "vllm serve"` / `pkill -f "VLLM::EngineCore"`**，那会误杀同机其他容器的任务。
本机清理只应针对自己启动的 PID（脚本用 `setsid` 启动并 `kill -TERM -- -$PID`）。执行前先确认目标卡空闲：

```bash
cd /home/s00910136/megaffn_opti
export REPO=/home/s00910136/megaffn_opti
export OUT=$REPO/diag_tp1_20261216
export CARD_A=4 CARD_B=5 PORT=9098
export PLUGIN=$REPO/benchmark/plugins/prefix_cache
for id in $CARD_A $CARD_B; do
  echo "=== NPU$id proc-mem ==="
  npu-smi info -t proc-mem -i $id
  echo "=== NPU$id memory ==="
  npu-smi info -t memory -i $id
done
# 两张卡都必须显示 "No process in device."，否则不要启动服务。
```

> 2026-12-16 执行记录：在 12:54–13:25 期间，NPU 0–7 被另一容器
> （cgroup `fe4c694…`，`/home/pr26321-0e26797-review`，Qwen3.5-397B TP=8，
> 每卡 HBM ~90/96 GB）的 idle vLLM 占用，导致 Qwen3.8-27B 服务无法启动。
> 已按用户指示暂停 NPU 步骤；重新执行前务必再次检查占用。

---

## 1. 已完成步骤与产物

| 指南步骤 | 状态 | 产物 |
|---|---|---|
| 0.1 目录/环境变量 | 完成 | `$OUT/{src,decode_prof,prefill_prof,mtp_sweep,logs}` |
| 0.2 硬件基线 | 完成 | `$OUT/00_hw_env.txt`（8×Ascend950DT 98304 MB；torch 2.10.0+cpu / torch_npu 2.10.0.post7 / vllm 0.34.0 / vllm_ascend path） |
| 1 源码抓取 | 完成 | `$OUT/src/01_vllm_source_dump.txt`（333 行）+ `$OUT/src/` 下 65 个 `vllm__*`/`vllm_ascend__*` 源文件；分析见 `$OUT/01_vllm_source_findings.md` |
| 2.1 汇总脚本 | 完成 | `$OUT/summarize_full_op_summary.py` |
| 2.2 DP1/DP2 PC90 场景与离线准备 | 已准备，**未运行** | `$OUT/configs/scenario_dp1_64k_30.json`、`scenario_dp2_64k_60.json`；已 `prepare` 到 `$OUT/run_work/{dp1_64k_30,dp2_64k_60}/prefix_cache_*/` |
| 4.2 lm_head FR-Spec 单算子 | 完成 | `$OUT/04b_lm_head_frspec_bench.txt`（见下文结果） |
| 2.3 / 3.1 / 3.2 / 4.1 | 脚本/数据已备，**未运行** | 见第 3 节命令 |

### 4.2 已完成结果（NPU4，cold-L2 median）
```text
V=248320 M=1 | 800.0 us (0.800 ms) | eff_BW=3.18 TB/s | 3x_draft=2.400 ms
V=248320 M=4 | 807.2 us (0.807 ms) | eff_BW=3.15 TB/s | 3x_draft=2.421 ms
V= 65536 M=1 | 223.7 us (0.224 ms) | eff_BW=3.00 TB/s | 3x_draft=0.671 ms
V= 65536 M=4 | 225.1 us (0.225 ms) | eff_BW=2.98 TB/s | 3x_draft=0.675 ms
V= 32768 M=1 | 120.5 us (0.120 ms) | eff_BW=2.79 TB/s | 3x_draft=0.361 ms
V= 32768 M=4 | 121.7 us (0.122 ms) | eff_BW=2.76 TB/s | 3x_draft=0.365 ms
V= 16384 M=1 |  67.7 us (0.068 ms) | eff_BW=2.48 TB/s | 3x_draft=0.203 ms
V= 16384 M=4 |  67.9 us (0.068 ms) | eff_BW=2.47 TB/s | 3x_draft=0.204 ms
```
重跑命令：
```bash
cd /home/s00910136/megaffn_opti
CARD_A=4 python3 diag_tp1_20261216/run_lm_head_bench.py \
  | tee diag_tp1_20261216/04b_lm_head_frspec_bench.txt
```
（结论：V=248320→65536 冷 L2 约 3.6× 加速；→32768 约 6.6×；→16384 约 11.8×。）

### 本机环境修复记录（可复现）
```bash
# vllm_ascend_C Python 3.11 编译（约 33 s）
mkdir -p /home/s00910136/megaffn_opti/build_vllm_ascend_C_py311
cd /home/s00910136/megaffn_opti/build_vllm_ascend_C_py311
PYBIND_DIR=$(python3 -m pybind11 --cmakedir)
cmake /home/tmp/qsa-src-1215b \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE=/usr/bin/python3.11 \
  -DPYTHON_INCLUDE_PATH=/usr/include/python3.11 \
  -DCMAKE_INSTALL_PREFIX=$PWD/out \
  -DCMAKE_PREFIX_PATH="$PYBIND_DIR" \
  -DSOC_VERSION=ascend950dt_9582 \
  -DTORCH_NPU_PATH=/usr/local/lib64/python3.11/site-packages/torch_npu \
  -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1
cmake --build . -j32
cp -v vllm_ascend_C.cpython-311-aarch64-linux-gnu.so \
  /home/tmp/qsa-src-1215b/vllm_ascend/
python3 -c "import vllm_ascend.utils as u; print(u.enable_custom_op())"  # True
```

---

## 2. 待执行通用准备

```bash
cd /home/s00910136/megaffn_opti
export REPO=/home/s00910136/megaffn_opti
export OUT=$REPO/diag_tp1_20261216
export CARD_A=4 CARD_B=5 PORT=9098
export PLUGIN=$REPO/benchmark/plugins/prefix_cache
export MODEL_PATH=/mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master
source $REPO/native_QMAQ_C1a/scripts/env.sh
# !!! env.sh 会把 PROJECT_ROOT 改到 native_QMAQ_C1a；后续请用上面的 $REPO/$OUT 绝对路径
```

已生成的场景配置文件（均使用 64K/128K、block_size=2048、target_hit_rate=0.9、warmup 模式、port 9098）：
- `$OUT/configs/scenario_dp1_64k_30.json`：DP=1，30 prompts，batch=1，64K/1K
- `$OUT/configs/scenario_dp2_64k_60.json`：DP=2，60 prompts，batch=2，64K/1K
- `$OUT/configs/scenario_b1_64k_30.json`：DP=1，30 prompts，batch=1，64K/1K（MTP 扫点用）
- `$OUT/configs/scenario_b1_128k_30.json`：DP=1，30 prompts，batch=1，128K/1K（MTP 扫点用）

若需重新生成/准备数据（纯 CPU，每个约 10 s）：
```bash
for sc in dp1_64k_30 dp2_64k_60 b1_64k_30 b1_128k_30; do
  PYTHONPATH=$PLUGIN python3 -m ais_bench_prefix_cache.cli prepare --mode text \
    --scenario $OUT/configs/scenario_${sc}.json
done
```

---

## 3. 待执行测试流程

### 3.1 步骤 2.2：剥离 DP=2 同步开销（64K PC90，无 Profiler）

脚本 `$OUT/run_pc90_session.sh <tag> <scenario> <devices> <dp> <clear_cache>` 会：
启动 `tools/prod_server_local.sh`（ROUTE1=0，DP/TP 按参数，prefix caching 开，MTP3，graph 1–128）→ 等 `/health` → 运行 AISBench PrefixCache `run` → 收集 analysis/ais json/csv 到 `$OUT/session_results/` → 只结束自己启动的进程组。

```bash
# (1) 单卡 DP=1 batch=1，30 prompts（首次 CLEAR_CACHE=1）
bash $OUT/run_pc90_session.sh dp1_64k_30 $OUT/configs/scenario_dp1_64k_30.json 4 1 1

# (2) 双卡 DP=2 batch=2，60 prompts（NPU4+5）
bash $OUT/run_pc90_session.sh dp2_64k_60 $OUT/configs/scenario_dp2_64k_60.json 4,5 2 0

# (3) 汇总 ITL/TPOT 对比 -> $OUT/02a_dp1_vs_dp2_itl.txt
python3 $OUT/collect_results.py dp
```
判读：若 `DP=2` 比 `DP=1` 的 ITL 多 >= 1.5 ms，则 DP=2 跨卡协调/一卡 prefill 拖住 decode 是明确瓶颈。
验收：`$OUT/02a_dp1_vs_dp2_itl.txt` 存在且两 session `failed_requests=0`、实际命中率约 90%。
注意：DP=2 场景的 `service.dp_size=2`，服务端 `DEVICE="4,5"`，AISBench 以单入口 DP2 路由。

### 3.2 步骤 2.3：64K / 128K Decode-Only Profiling（DP=1, batch=1, MTP3）

`$OUT/tools/profile_qmaq_smallm_local.sh` 与仓库原脚本一致，仅固定 HERE/PROJECT 并调用 `prod_server_local.sh`；内部固定 `PREFIX_CACHING=0`，`BATCH=1 NPROMPTS=1`，等待首 token 后 start_profile 5 s。
注意：脚本会自己启动/停止服务；运行前确保 NPU4 空闲且端口 9098 未被占。

```bash
# 64K decode-only
ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE=4 DP=1 \
  MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION=0.90 \
  BATCH=1 NPROMPTS=1 MAX_TOKENS=1024 PROFILE_SECONDS=5 \
  DATASET=$REPO/native_QMAQ_C1a/out/longctx/data/gsm8k_64k_1k_500.jsonl \
  PORT=9098 OUTDIR=$OUT/decode_prof/64k_m4 CLEAR_CACHE=1 \
  bash $OUT/tools/profile_qmaq_smallm_local.sh

# 128K decode-only（服务重启；compile cache 已存在可用 CLEAR_CACHE=0）
ROUTE1=0 FFN_SCHEME_A_ENABLE=0 DEVICE=4 DP=1 \
  MAX_MODEL_LEN=153600 GPU_MEMORY_UTILIZATION=0.90 \
  BATCH=1 NPROMPTS=1 MAX_TOKENS=1024 PROFILE_SECONDS=5 \
  DATASET=$REPO/native_QMAQ_C1a/out/longctx/data/gsm8k_128k_1k_250.jsonl \
  PORT=9098 OUTDIR=$OUT/decode_prof/128k_m4 CLEAR_CACHE=0 \
  bash $OUT/tools/profile_qmaq_smallm_local.sh

# 导出 op_summary CSV 并生成 Top-35（按 vllm 0.34 实际 PROF 目录自动查找）
for case in 64k_m4 128k_m4; do
  for P in $(find $OUT/decode_prof/$case/traces -maxdepth 3 -type d -name 'PROF_*'); do
    msprof --export=on --output="$P" --summary-format=csv
  done
  python3 $OUT/summarize_full_op_summary.py $OUT/decode_prof/$case/traces \
    --phase decode --top 35 --out-csv $OUT/02b_decode_${case}_top35.csv \
    | tee $OUT/02b_decode_${case}_top35.txt
done
```
验收：
1. `QMM M histogram` 中不出现 `>= 1024` 的 prefill 行（否则等待时间拉长后重采）；
2. 表格中可见 `QuantFlashAttn`（本机为 QFA / `quant_flash_attn` 相关 op）的 Block Num、
   `RecurrentGatedDeltaRule`/`CausalConv1d`、`MatMulV3`（lm_head）、`Slice` 及 `Gap (ms/step)`；
3. 如果 PROF 目录层级不同，用 `find $OUT/decode_prof/$case/traces -name 'op_summary_*.csv'` 定位后
   直接把 `$OUT/decode_prof/$case/traces` 传给汇总脚本即可（脚本递归 glob）。

### 3.3 步骤 3.1：64K 全量 Prefill-Only Trace

脚本 `$OUT/run_prefill_64k.sh`：单卡 NPU4 DP=1，`PREFIX_CACHING=1`，`PROFILER_DIR=$OUT/prefill_prof/64k_prefill/traces`，短请求热身→`/start_profile`→发 1 条 64K prompt（`gsm8k_64k_1k_500.jsonl` 第 0 行，chat/completions, max_tokens=1）→`/stop_profile`→停服务。

```bash
bash $OUT/run_prefill_64k.sh
for P in $(find $OUT/prefill_prof/64k_prefill/traces -maxdepth 3 -type d -name 'PROF_*'); do
  msprof --export=on --output="$P" --summary-format=csv
done
python3 $OUT/summarize_full_op_summary.py $OUT/prefill_prof/64k_prefill/traces \
  --phase prefill --top 35 --out-csv $OUT/03a_prefill_64k_top35.csv \
  | tee $OUT/03a_prefill_64k_top35.txt
```
验收：输出中显示 `>= 4096` 的 prefill 行；保存墙钟到 `$OUT/03a_prefill_64k_wall.txt`。

### 3.4 步骤 3.2：128K PC90 Suffix Prefill Trace

脚本 `$OUT/run_prefill_128k_suffix.sh`：
1. 启动同配置服务（`PREFIX_CACHING=1`，`PROFILER_DIR=$OUT/prefill_prof/128k_pc90_suffix/traces`）；
2. `/reset_prefix_cache` 清缓存；
3. 用已 prepare 的 `run_work/b1_128k_30/...manifest.json` 中的 `warmup.plan[0].prompt`
   （input_tokens=120832，覆盖 118784 公共前缀）发 `/v1/completions` max_tokens=1 预热；
4. `/start_profile` → 发 `full.jsonl` 第 0 行的 `question`（131072 tokens，shared_prefix=118784）
   `/v1/completions` max_tokens=1（PC90 suffix prefill）→ `/stop_profile` → 停服务。

```bash
bash $OUT/run_prefill_128k_suffix.sh
for P in $(find $OUT/prefill_prof/128k_pc90_suffix/traces -maxdepth 3 -type d -name 'PROF_*'); do
  msprof --export=on --output="$P" --summary-format=csv
done
python3 $OUT/summarize_full_op_summary.py $OUT/prefill_prof/128k_pc90_suffix/traces \
  --phase prefill --top 35 --out-csv $OUT/03b_prefill_128k_pc90_suffix_top35.csv \
  | tee $OUT/03b_prefill_128k_pc90_suffix_top35.txt
```
验收：`>= 4096` prefill 行；来自 PC90 请求的 suffix 预填充（vLLM 日志/usage 可印证命中）。
若 `PROF_*` 目录为空，检查服务端日志中 `--profiler-config` 是否启用
（`torch_profiler_dir` 已由 `PROFILER_DIR` 传入 prod_server）。

### 3.5 步骤 3.3：`03c_fla_gdn_oom_traceback.txt`

`/home/s00910136`、`$OUT`、`/home/tmp` 和仓库内均未找到 12-14 `fla_npu GDN kernel:
aoti_torch_empty_strided` 的原始 server log（该日志不在这台机器的共享目录里）。
若后续拿到原始 server log，可执行：
```bash
# 用法：LOGFILE=/path/to/server.log bash -c 的 python 提取匹配行前后各 40 行
python3 - "$LOGFILE" "$OUT/03c_fla_gdn_oom_traceback.txt" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8", errors="replace").read().splitlines()
hits = [i for i,l in enumerate(lines)
        if "aoti_torch_empty_strided" in l or "fla_npu" in l and ("GDN" in l or "OOM" in l or "out of memory" in l.lower())]
out, seen = [], set()
for i in hits:
    for j in range(max(0,i-40), min(len(lines), i+41)):
        if j not in seen:
            out.append(f"{j+1}: {lines[j]}"); seen.add(j)
open(dst,"w").write("\n".join(out)+"\n")
print("wrote", dst, "lines", len(out))
PY
```
同时记录：本机当前 vllm_ascend 0.19.1rc2 的 fla_npu 包为
`/usr/local/lib/python3.11/site-packages/fla_npu/__init__.py`（26.11.0.dev20261126）；
若后续复现，直接抓 server log 对应段落。

### 3.6 步骤 4.1：MTP 步数扫点（K=1..5，64K & 128K PC90 batch=1, 30 prompts）

`$OUT/run_mtp_sweep.sh "1 2 3 4 5"` 按指南直接 `vllm serve`：
- `--speculative-config {"method":"qwen3_5_mtp","num_speculative_tokens":K}`
- `--compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32,48,64,128],"cudagraph_mode":"FULL_DECODE_ONLY"}'`
- 其余生产 flags（kv-cache mxfp8、prefix caching、max-model-len 153600、max-num-batched-tokens 16384、max-num-seqs 32、gpu-mem 0.90、dtype bfloat16、quant ascend、weight_nz_mode=2、enable_cpu_binding、async-scheduling）
- **本机差异**：`VLLM_USE_FASTOKENS=0`（指南写 1，但本机无 fastokens 包）；无需 QMAQ vendor
- 每个 K 启动一次服务，依次跑 64K/128K 两个场景；两场景之间调用
  `POST /reset_prefix_cache` 清空前缀缓存，避免 64K 缓存影响 128K 命中率；
- 每个 case 收集 analysis（含 `actual.spec_decode.global_draft_acceptance_rate` /
  `global_mean_acceptance_length`）和 AIS CSV（TTFT/TPOT/ITL/Output）到 `$OUT/session_results/`。

```bash
# 建议先单测 K=3 验证流程，再全扫
bash $OUT/run_mtp_sweep.sh "3"
bash $OUT/run_mtp_sweep.sh "1 2 4 5"
# 生成 $OUT/04a_mtp_sweep.csv（列：case,K,hit_rate,output_tps,ttft_avg_ms,tpot_avg_ms,itl_avg_ms,mean_accept_rate,mean_accept_len）
python3 $OUT/collect_results.py mtp
```
验收：`04a_mtp_sweep.csv` 含 K=1..5、64k/128k 两 case 的接受率、平均接受长度、ITL/TPOT；
`cudagraph_capture_sizes` 含 1..6；每个 session `hit_rate≈0.90`。
服务端日志在 `$OUT/mtp_sweep/logs/mtp_k${K}_server.log`（同时把 acceptance/spec_decode 行抓入
`$OUT/mtp_sweep/k${K}_{case}_accept.txt`）。

---

## 4. 步骤 5：汇总、打包与自检（完成后执行）

```bash
cd /home/s00910136/megaffn_opti
export REPO=/home/s00910136/megaffn_opti
export OUT=$REPO/diag_tp1_20261216
ls -lh \
  $OUT/00_hw_env.txt \
  $OUT/src/01_vllm_source_dump.txt \
  $OUT/02a_dp1_vs_dp2_itl.txt \
  $OUT/02b_decode_64k_m4_top35.txt \
  $OUT/02b_decode_128k_m4_top35.txt \
  $OUT/03a_prefill_64k_top35.txt \
  $OUT/03b_prefill_128k_pc90_suffix_top35.txt \
  $OUT/03c_fla_gdn_oom_traceback.txt \
  $OUT/04a_mtp_sweep.csv \
  $OUT/04b_lm_head_frspec_bench.txt

tar -czf $REPO/diag_tp1_20261216_bundle.tar.gz -C $OUT \
  00_hw_env.txt src 01_vllm_source_findings.md TEST_PROCEDURE.md \
  02a_dp1_vs_dp2_itl.txt 02b_decode_*.txt 02b_decode_*.csv \
  03a_prefill_*.txt 03a_prefill_*.csv 03b_prefill_*.txt 03c_fla_gdn_oom_traceback.txt \
  04a_mtp_sweep.csv 04b_lm_head_frspec_bench.txt 2>/dev/null || true
ls -lh $REPO/diag_tp1_20261216_bundle.tar.gz
```

回传前 5 项自检（对应指南）：
- [ ] `00_hw_env.txt` 确认两张卡 HBM 档位一致且采集前无残留进程（本机全 96 GiB，需检查 NPU4/5 空闲）。
- [ ] `02b_decode_64k_m4_top35.txt` / `128k` 的 QMM M histogram 无 >=1024 prefill 混入，并包含 QFA/QuantFlashAttn Block Num。
- [ ] `03a_prefill_64k_top35.txt` 与 `03b_prefill_128k_pc90_suffix_top35.txt` 均显示 >=4096 prefill 行。
- [ ] `04a_mtp_sweep.csv` 记录 K=1..5 接受率、平均接受长度、ITL、TPOT，且 cudagraph sizes 含 1,2,3,4,5,6。
- [ ] `src/` 已包含 Qwen3_5 GDN、Attention、qwen3_5_mtp 和融合 pass 的 `.py` 源码（本机还复制了 spec_decode/mtp 等新路径）。

---

## 5. 已准备脚本/文件清单

```text
diag_tp1_20261216/
├── 00_hw_env.txt
├── 01_vllm_source_findings.md        # 本机源码四个问题的行号级答案
├── TEST_PROCEDURE.md                 # 本文件
├── 04b_lm_head_frspec_bench.txt      # 已完成
├── summarize_full_op_summary.py
├── collect_results.py                # 汇总 02a / 04a
├── run_pc90_session.sh               # 2.2 通用 PC90 session runner
├── run_prefill_64k.sh                # 3.1
├── run_prefill_128k_suffix.sh        # 3.2
├── run_mtp_sweep.sh                  # 4.1
├── run_lm_head_bench.py              # 4.2
├── tools/prod_server_local.sh        # prod_server 的本机适配副本
├── tools/profile_qmaq_smallm_local.sh
├── configs/scenario_{dp1_64k_30,dp2_64k_60,b1_64k_30,b1_128k_30}.json
├── run_work/                         # 已 prepare 的 prefix-cache 数据集/Manifest
├── src/                              # 源码 dump + 65 份关键源码
├── decode_prof/ prefill_prof/ mtp_sweep/ logs/ session_results/
```

---

## 6. 执行状态补充

- 按用户 2026-12-16 指示「先不执行，将测试流程保存到 md 文件」，本文件保存后未再启动任何 NPU 测试。
- 后台 NPU 空闲监控记录：`NPU4 and NPU5 are free at 2026-12-16T13:36:33+08:00`
  （另一个容器的占用已释放）；如需恢复执行，从第 3 节开始按顺序运行即可。
- 已完成并保留的产物：`00_hw_env.txt`、`src/`（333 行 source dump + 65 份源码）、
  `01_vllm_source_findings.md`、`summarize_full_op_summary.py`、
  `04b_lm_head_frspec_bench.txt`、四份 prepared 场景配置及 `run_work/` 数据集。
