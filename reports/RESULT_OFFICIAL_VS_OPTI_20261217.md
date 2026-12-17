# TP=1 无量化改动优化：Official vs Opti AISBench 性能对比结果

日期：2026-12-17
模型：`Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，W8A8 MXFP8，64 层 =
48 GDN + 16 Full Attention，1 层 MTP，`lm_head` 保持 BF16，V=248320）
硬件/运行时：Ascend950DT 96 GiB（NPU6，单卡 TP=1、DP=1），CANN 9.2.1，
Python 3.12.16，vLLM 0.30.0 (`ced6857`)，vllm-ascend `0.30.1.dev61+gf793d4821`，
fla_npu 26.9.1。

---

## 1. 实现内容（Opti arm）

| 模块 | 实现 | 开关 / 参数 |
| :--- | :--- | :--- |
| PR-1 Draft BF16 FR-Spec | `Qwen3_5MTP` 短表 BF16 权重切片 + `[M, V_short]` logits + local→global id 映射（兼容 ACL Graph 捕获包装器 `ModelWithContext`） | `VLLM_MTP_FRSPEC_VOCAB_PATH=tp1_opti/pr1_frspec/vocab/frspec_vocab_32768.pt` |
| PR-1 MTP K | K=5（官方基线 K=3） | `--speculative-config {"method":"qwen3_5_mtp","num_speculative_tokens":5}` |
| PR-3A | GDN `core_attn_out` 由 `torch.zeros` 改 `torch.empty` + padding 尾部清零 | `VLLM_ASCEND_GDN_FAST_FRONT=1` |
| PR-3B | `fused_gdn_gating` strided fast Triton kernel（支持 `ba` 切片视图、BLK_HEADS=64 单次列覆盖、删除 `b/a.contiguous()`） | `VLLM_ASCEND_GDN_FAST_FRONT=1` |

Official arm：同一份代码，上述开关关闭（`VLLM_MTP_FRSPEC_VOCAB_PATH=""`、
`VLLM_ASCEND_GDN_FAST_FRONT=0`、`num_speculative_tokens=3`）。

补丁：
- `tp1_opti/patches/01_pr1_frspec_vllm_qwen3_5_mtp.patch`
- `tp1_opti/patches/02_pr1_pr3_vllm_ascend.patch`

未在本轮实现（规格书 §2.4 已给出设计）：PR-2（128K PC90 2-block 缓存回退与
Prefill Gap）、PR-3C（GDN Norm+Quant 共享融合）、PR-3D（`in_proj_qkvz+ba` 合并）、
PR-4（剩余 Slice 融合/完整 Host Gap 拆解）。

## 2. 单元与正确性验证

### 2.1 FR-Spec 词表
- 构建：`corpus_train.txt` 8,981,651 tokens；`V=32768` 训练语料覆盖率 99.9720%，
  `V=65536` 99.9988%。
- 留出 100 题验证集（中文问答 30 + 代码生成 30 + 英文 GSM8K 40）：
  - `V=32768`: prompt 99.4439%，reference 96.4781%，总体 **99.1324%**（门槛 96.5% PASS）
  - `V=65536`: prompt 99.7978%，reference 98.3725%，总体 **99.6479%**（门槛 98.5% PASS）
- 启动自检：`full_vs_short max_abs_diff=0.0000e+00`；短表 logits 与全词表
  logits 在 shortlist 列上逐元素一致；`lm_head.weight` 未被修改
  （`origin_lm_head_untouched=True`，BF16 切片 320 MiB）。

### 2.2 PR-3B GDN gating kernel
`tp1_opti/reports/gdn_fast_front_test.txt`：
- M∈{1,4,6,32,4096,16384}，strided / contiguous 输入下 vs 官方 kernel：
  `max|Δg|=0.000e+00`，`beta_output` 逐位一致 → 全部 PASS。
- Prefill 规模 M=16384 host-loop：fast 38.2 us/call vs official 47.6 us/call（~20%）。
  Decode M=4/6 host-loop 为 Python 发射开销主导（~36-38 us），不作为 kernel 指标；
  端到端收益见 AISBench 结果。

### 2.3 T=0 贪心输出一致性
`tp1_opti/reports/correctness_t0_report.md`：5 条中英文 prompt（输出 3~128 tokens）
official vs opti 全部 `identical_text=True`，**PASS**。

## 3. AISBench Official vs Opti 性能对比

负载：AISBench `ais_bench_prefix_cache` 已 prepare 场景 `scenario_b1_64k_30.json`
与 `scenario_b1_128k_30.json`（block_size=2048，target_hit_rate=0.9 warmup 模式，
30 prompts，输入 64K/128K，输出 1024，batch=1，DP=1，TP=1，NPU6）。
共同启动参数：mxfp8 KV cache、prefix caching、max-model-len 153600、
max-num-batched-tokens 16384、max-num-seqs 32、gpu-mem 0.90、
`cudagraph_mode=FULL_DECODE_ONLY`、
`cudagraph_capture_sizes=[1,2,3,4,5,6,8,12,16,24,32,48,64,128]`、
async-scheduling、`weight_nz_mode=2`、`enable_cpu_binding=true`、
`VLLM_USE_FASTOKENS=0`。

| Case | Arm | hit_rate | Output tok/s | TTFT avg ms | TPOT avg ms | ITL avg ms | accept_rate | accept_len | failed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K PC90 | official (K=3) | 0.8906 | 159.96 | 1307.4 | 5.00 | 19.70 | 0.9903 | 3.971 | 0 |
| 64K PC90 | opti (K=5+FRSpec32K+GDN) | 0.8906 | 216.21 | 1301.6 | **3.40** | 18.20 | 0.8918 | 5.459 | 0 |
| 128K PC90 | official (K=3) | 0.8984 | 117.71 | 3234.3 | 5.30 | 21.10 | 0.9932 | 3.980 | 0 |
| 128K PC90 | opti (K=5+FRSpec32K+GDN) | 0.8984 | 145.87 | 3270.2 | **3.70** | 20.00 | 0.8994 | 5.497 | 0 |

### Deltas (opti vs official)
| Case | ΔTPOT | ΔITL | ΔTTFT | ΔOutput | Δaccept_len |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 64K PC90 | **-1.60 ms (-32.0%)** | -1.50 ms (-7.6%) | -5.8 ms (-0.4%) | **+35.2%** | +1.488 |
| 128K PC90 | **-1.60 ms (-30.2%)** | -1.10 ms (-5.2%) | +35.9 ms (+1.1%) | **+23.9%** | +1.517 |

判读：
1. 两臂命中率完全一致（0.8906 / 0.8984），failed=0，无 OOM。
2. FR-Spec 将 Draft `lm_head` 从 248320 词表缩到 32768（参考 `04b_lm_head_frspec_bench.txt`
   冷 L2 单次 800.0→120.5 us）；K=5 后单步 ITL 反而低于官方 K=3
   （64K 18.20 vs 19.70 ms），同时平均接受长度从 3.97 提升到 5.46，使 TPOT 下降 ~32%。
3. Opti 的 Draft 接受率 89.2%/89.9% 低于官方 99.0%/99.3%，原因是 32K 短表对
   PC90 生成序列 top-1 token 覆盖约为 ~90%（部分 next-token 不在短表内，被 Target
   合法拒绝），但仍获得显著净收益；若需更高接受率可切 `frspec_vocab_65536.pt`。
4. 128K TTFT 无改善（+35.9 ms / +1.1%，预填充路径未改动，PR-2 未实现）。
5. 对照任务书 §9.2 核心门禁：
   - 64K PC90 TPOT **3.40 ms ≤ 3.5 ms（PASS）**，TTFT 1.30 s 持平；
   - 128K PC90 TPOT **3.70 ms ≤ 3.7 ms（PASS，压线）**；TTFT 降幅 >=18% **未达成**
     （依赖未实现的 PR-2）；
   - 其余 DP2 / 64K 非 PC / 16K 稳态 / 真实多样语料 / GSM8K 200 题精度门禁本轮未执行。

## 4. 复现命令

```bash
cd /home/s00910136/megaffn_opti
# 词表与覆盖率
python3 tp1_opti/pr1_frspec/prepare_corpus.py
python3 tp1_opti/pr1_frspec/build_frspec_vocab.py \
  --model /mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master \
  --corpus tp1_opti/pr1_frspec/corpus/corpus_train.txt \
  --sizes 32768 65536 --out-dir tp1_opti/pr1_frspec/vocab
python3 tp1_opti/pr1_frspec/validate_frspec_vocab.py \
  --model /mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master \
  --vocab tp1_opti/pr1_frspec/vocab/frspec_vocab_32768.pt \
          tp1_opti/pr1_frspec/vocab/frspec_vocab_65536.pt \
  --val-jsonl tp1_opti/pr1_frspec/corpus/real_diverse_100.jsonl
# GDN kernel 单测
ASCEND_RT_VISIBLE_DEVICES=6 python3 tp1_opti/scripts/test_gdn_fast_front.py
# Official vs Opti AISBench（NPU6）
bash tp1_opti/common/cleanup_npu.sh 6
bash tp1_opti/scripts/run_ab_compare.sh 6 "official opti"
python3 tp1_opti/scripts/collect_ab_compare.py
python3 tp1_opti/scripts/compare_correctness.py
```

原始产物：`tp1_opti/reports/raw/{official,opti}_{64k,128k}_{analysis.json,ais.csv,ais.json}`、
`tp1_opti/reports/ab_compare_summary.csv`、`tp1_opti/reports/ab_compare_tables.md`、
`tp1_opti/reports/gdn_fast_front_test.txt`、`tp1_opti/reports/frspec_vocab_validation.txt`、
`tp1_opti/reports/correctness_t0_report.md`、服务日志 `tp1_opti/logs/server_*.log`。
