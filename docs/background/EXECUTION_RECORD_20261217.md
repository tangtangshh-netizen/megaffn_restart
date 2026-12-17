# TP=1 非低精量化诊断：2026-12-17 执行记录

## 0. 执行环境（与 2026-12-16 文档的差异）

- 执行容器主机：`195-121-28-12.dc.kpn.net`（NFS 共享 `/home/s00910136/megaffn_opti`）。
  文档原记录的 `195-121-4-20` / Python 3.11.6 / vLLM 0.34.0 /
  vllm-ascend 0.19.1rc2（`/home/tmp/qsa-src-1215b`）容器已不存在；本次容器运行：
  - CANN 9.2.1，Python 3.12.16，torch 2.10.0+cpu，torch_npu 2.10.0.post7
  - vLLM **0.30.0**（`/vllm-workspace/vllm`，commit `ced6857`）
  - vllm-ascend **0.30.1.dev61+gf793d4821**（`/vllm-workspace/vllm-ascend`）
  - `fla_npu` = `flash-linear-attention-npu-a5` 26.9.1
  - `VLLM_USE_FASTOKENS=0`（沿用 `tools/prod_server_local.sh`）
- 因此：本次 profiling/性能数据对应 **vLLM 0.30.0 栈**；
  步骤 1 的 `01_vllm_source_findings.md` 与 `src/` 中 65 份源码来自 0.34.0 容器。
  `src/` 另补充了当前 0.30.0 运行时的 `attention_c8_mxfp.py`、`mxfp_c8.py`、
  `ops/gdn.py` 以及 `01_vllm_source_dump_current_v030.txt`，便于对照。

## 1. 卡选择

- NPU4/5 在整个时段（00:40–02:11+）被另一容器的 vLLM 占用（HBM ~89–90 GB/卡，
  利用率 100%），未触碰。
- 经用户确认改用空闲的对称卡 **NPU6（单卡）与 NPU6+7（DP=2）**：
  均为 Ascend950DT，98304 MiB，4000 MHz；每次启动前及结束后均确认
  `No process in device.`。

## 2. 各步骤执行结果与产物

### 2.2 DP=1 vs DP=2 64K PC90 — `02a_dp1_vs_dp2_itl.txt`

| session | hit_rate(actual) | failed | output_tps | TTFT_avg ms | TPOT_avg ms | ITL_avg ms | accept_len |
|---|---:|---:|---:|---:|---:|---:|---:|
| dp1_64k_30 (NPU6, DP1,b1) | 0.890625 | 0 | 153.9204 | 1560.8 | 5.0 | 19.7 | 3.971 |
| dp2_64k_60 (NPU6+7, DP2,b2) | 0.890625 | 0 | 300.9243 | 1383.9 | 5.2 | 20.5 | 3.929 |

- `delta_ITL_ms(D2-D1)=0.800`（< 1.5 ms 判读阈值）；
  `delta_TPOT_ms(D2-D1)=0.200`。
- 结论：未观察到 DP=2 跨卡同步造成 >=1.5 ms 的 ITL 抬升。

### 2.3 Decode-only Profiling — `02b_decode_64k_m4_top35.{txt,csv}` / `02b_decode_128k_m4_top35.{txt,csv}`

| case | steps | kernel ms/step | wall ms/step | Gap ms/step | QMM M hist | QFA(Block Num) ms/step | MatMulV3(lm_head) ms/step |
|---|---:|---:|---:|---:|---|---:|---:|
| 64K decode | 243 | 18.91 | 20.73 | 1.82 (8.8%) | {1:2430, 4:75087} | M=4: 1.302 (Blk 28) + M=1: 0.122 (Blk 28) | 3.135 |
| 128K decode | 233 | 19.92 | 21.63 | 1.71 (7.9%) | {1:2330, 4:71997} | M=4: 2.182 (Blk 28) + M=1: 0.221 (Blk 28) | 3.134 |

- QMM M histogram 无 >=1024 prefill 混入。
- 128K 相比 64K：Decode 墙钟 +0.90 ms/step，主要来自 QuantFlashAttn
  （M=4 1.302→2.182 ms/step，QFA 合计 1.424→2.403 ms/step，+0.98 ms/step）。
- Slice 合计 352 次/step（64K：144+48+48+96 等）；RecurrentGatedDeltaRule
  48 次/step（0.514 ms/step），CausalConv1d 48 次/step（0.362 ms/step）。
- 注意：torch_npu profiler `stop_profile` 在当前栈上会同步解析约 3 分钟，
  期间引擎暂停（decode client 总耗时 206 s 即包含该解析停顿）；5 s 录制窗口内
  的 op_summary 步数与步间时间正常（243 步 / 5.036 s）。

### 3.1 64K 全量 Prefill — `03a_prefill_64k_top35.{txt,csv}`, `03a_prefill_64k_wall.txt`

- 墙钟：**9.143 s**（65536 prompt tokens，4 个 16384-token chunk）。
- Op 汇总：kernel sum 8651.40 ms，wall span 9017.67 ms，Gap 366.26 ms（4.1%）；
  每 chunk kernel 2162.85 ms / wall 2254.42 ms / gap 91.57 ms。
- 占比：QMM 合计 ~60.8%；QuantFlashAttn 20.7%（26349 us × 68，Blk 28）；
  GDN chunk（ChunkGatedDeltaRuleFwdPrepare 4.45% + ChunkFwdH 1.88% +
  ChunkFwdO 1.32% + gating 0.13%）= ~7.8%；CausalConv1d 1.63%；
  split_qkv_rmsnorm_mrope 1.04%；AddRmsNormDynamicMxQuant 0.92%。
- 修复：`summarize_full_op_summary.py` 增加 N/A 浮点容错，并将 prefill 分类改为
  同时识别 batch-first 的 GDN chunk 行（如 `1,16,16384,128`），否则会漏掉
  ~662 ms（7.6%）的 48 层 GDN chunk kernel。

### 3.2 128K PC90 Suffix Prefill — `03b_prefill_128k_pc90_suffix_top35.{txt,csv}`

- 预热：`warmup` 120832 tokens 全量 prefill 墙钟 19.336 s。
- 被测 PC90 请求：131072 tokens（共享前缀 118784），墙钟 **4.298 s**。
- Op 汇总：kernel sum 3464.82 ms，wall span 4063.29 ms，Gap 598.47 ms（14.7%）。
- Trace 显示实际处理了 **两个 chunk：4096 + 12288 = 16384 tokens**；对应有效缓存命中
  131072-16384=114688 tokens（87.5%），比 manifest 理论命中 118784（90.625%）
  少 4096 tokens（2 个 2048 block）。引擎日志累计 Prefix cache hit rate 45.5%，
  与此一致（warmup 120832 全 miss + 请求命中 114688）。该现象与混合 GDN/前缀缓存
  对齐相关，值得后续任务书关注。
- 占比：QuantFlashAttn 51.6%（12288 chunk 80403 us ×17 + 4096 chunk 24729 us ×17，
  Blk 28）；QMM 合计 ~33%；GDN chunk ~3.7%；CausalConv1d ~1.0%。

### 3.3 fla_npu GDN OOM 栈 — `03c_fla_gdn_oom_traceback.txt`

- 12-14 原始 server log 在本机未找到，文件内已注明搜索范围与当前 fla_npu 版本；
  待拿到原始 log 后按 TEST_PROCEDURE 3.5 提取。

### 4.1 MTP 扫点 K=1..5 — `04a_mtp_sweep.csv`

- 每 K 使用 `cudagraph_capture_sizes=[1,2,3,4,5,6,8,...]`（日志已确认），
  每个 K 的 64K/128K 两 case 之间 `POST /reset_prefix_cache` 返回 200
  （需 `VLLM_SERVER_DEV_MODE=1` 开启 v0.30 dev endpoint）。
- 64K hit_rate=0.890625，128K hit_rate=0.8984375（所有 K 一致）。
- 64K：K=1/2/3/4/5 → TPOT 9.0/6.1/5.0/4.3/3.8 ms，ITL 18.0/18.2/19.7/20.9/22.3 ms，
  accept_len 1.995/2.986/3.971/4.931/5.851，accept_rate 99.5/99.3/99.0/98.3/97.0 %，
  output_tps 96.6/135.6/159.9/180.4/195.7。
- 128K：K=1/2/3/4/5 → TPOT 9.5/6.5/5.3/4.5/4.1 ms，ITL 18.9/19.4/21.1/22.3/24.0 ms，
  accept_len 1.995/2.989/3.980/4.949/5.874，accept_rate 99.5/99.5/99.3/98.7/97.5 %，
  output_tps 78.8/103.4/117.3/129.9/136.8。
- TTFT 两 case 随 K 基本不变（64K ~1.31–1.35 s，128K ~3.23–3.27 s）。
- K=3/5 日志末尾各有 8 行 `EngineDeadError`，发生在脚本 kill 服务进程组时
  （03:13:40 / 04:04:25 与 stopping 时间一致），不在请求期间；所有 session
  failed_requests=0。

### 4.2 lm_head FR-Spec 单算子 — 沿用 `04b_lm_head_frspec_bench.txt`

V=248320→65536 约 3.6×，→32768 约 6.6×，→16384 约 11.8×。

## 3. 代码改动清单（仅本诊断目录）

- `run_pc90_session.sh` / `run_mtp_sweep.sh`：analysis/manifest 收集路径增加
  `prefix_cache_*/result/` 匹配（场景 output_dir 与 prepared 实际目录不一致）。
- `run_mtp_sweep.sh`：增加 `VLLM_SERVER_DEV_MODE=1` 以启用 `/reset_prefix_cache`。
- `run_prefill_64k.sh` / `run_prefill_128k_suffix.sh`：`DEVICE="${CARD_A:-4}"`。
- `summarize_full_op_summary.py`：float `N/A` 容错；prefill 阶段识别 batch-first
  shape 中的 prefill_len 维度（恢复 GDN chunk 算子统计）。
