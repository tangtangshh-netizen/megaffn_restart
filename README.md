# megaffn_restart

Qwen3.8-27B（TP=1，无量化改动）端到端性能优化项目归档。
本仓库保存了从诊断 -> 软件规格 -> 代码实现 -> 单元/一致性验证 -> official vs opti AISBench 对比的完整内容。

## 1. 方案概要

目标模型：`Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，W8A8 MXFP8，
64 层 = 48 GDN Linear Attention + 16 Full Attention，1 层 MTP，
H=5120，I=17408，V=248320，`lm_head` 保持 BF16）。

实测运行环境：Ascend950DT 96 GiB（NPU6/NPU7），CANN 9.2.1，Python 3.12.16，
vLLM 0.30.0（`/vllm-workspace/vllm`，commit `ced6857`），
vllm-ascend `0.30.1.dev61+gf793d4821`（`/vllm-workspace/vllm-ascend`，commit `f793d4821`），
fla_npu 26.9.1。

### 已实现并验证的优化
| 编号 | 内容 | 开关 |
| :--- | :--- | :--- |
| PR-1 | Draft 侧无损 BF16 FR-Spec：Draft `lm_head` 从 248320 词表切片为 BF16 短表（V=32768/65536），`compute_logits` 仅返回 `[M, V_short]` logits，输出 local→global token id 映射；兼容 ACL Graph 捕获包装器 `ModelWithContext` | `VLLM_MTP_FRSPEC_VOCAB_PATH` |
| PR-3A | GDN `core_attn_out` 由 `torch.zeros` 改为 `torch.empty`，仅对 padding 尾部清零 | `VLLM_ASCEND_GDN_FAST_FRONT=1` |
| PR-3B | `fused_gdn_gating` strided fast Triton kernel：支持 `ba` 非连续切片视图，删除 `b/a.contiguous()` 的 `Slice(4,96)`，BLK_HEADS=64 单次列覆盖，A_log/dt_bias 循环外加载 | `VLLM_ASCEND_GDN_FAST_FRONT=1` |
| 启动配置 | MTP 深度 `num_speculative_tokens` 由启动参数控制（K=3/5）；`cudagraph_capture_sizes` 显式包含 1..6 | `--speculative-config` / `--compilation-config` |

未实现（规格书 §2.4 给出设计）：PR-2（128K PC90 2-block 缓存回退 + Prefill Gap）、
PR-3C（GDN Norm+Quant 共享融合）、PR-3D（`in_proj_qkvz+ba` 合并）、PR-4（剩余 Slice 融合/Host Gap）。

### 关键测试结果
1. **DP=1，batch=1，64K/128K PC90（official K=3 vs opti K=5+FRSpec32K+GDN）**
   - 64K TPOT `5.00 -> 3.40 ms (-32.0%)`，ITL `19.70 -> 18.20 ms (-7.6%)`，Output `+35.2%`；
   - 128K TPOT `5.30 -> 3.70 ms (-30.2%)`，ITL `21.10 -> 20.00 ms (-5.2%)`，Output `+23.9%`；
   - hit_rate 两臂一致（0.8906 / 0.8984），failed=0；T=0 输出逐字一致。
   详见 `docs/RESULT_OFFICIAL_VS_OPTI_20261217.md`。
2. **DP=2，batch=4，K=3 两臂一致（固定 Draft 提议数，对比其余 opti 修改：FR-Spec + GDN fast front）**
   - 64K TPOT `6.40 -> 6.10 ms (-4.7%)`，ITL `25.50 -> 23.90 ms (-6.3%)`，Output `+7.4%`；
   - 128K TPOT `8.30 -> 7.90 ms (-4.8%)`，ITL `33.10 -> 31.60 ms (-4.5%)`，Output `+7.5%`；
   - hit_rate 两臂一致（0.8812 / 0.8974），failed=0；T=0 输出逐字一致。
   详见 `docs/RESULT_DP2_B4_K3_OFFICIAL_VS_OPTI_20261217.md`。

### FR-Spec 词表验证
- 训练语料：`corpus_train.txt.gz` 解压后 8,981,651 tokens；V=32768 覆盖率 99.9720%，V=65536 99.9988%。
- 留出 100 题验证集（中文问答 30 + 代码生成 30 + GSM8K 40）：
  V=32768 总覆盖率 **99.1324%**（门槛 96.5% PASS）；V=65536 **99.6479%**（门槛 98.5% PASS）。

## 2. 目录结构
```
megaffn_restart/
├── README.md                         本文件
├── docs/
│   ├── SPEC_TP1_NO_QUANT_OPTI.md     软件规格书（设计/接口/验收/未实现 PR 设计）
│   ├── DESIGN_IMPLEMENTATION_NOTES.md 实现设计与关键问题记录
│   ├── RESULT_OFFICIAL_VS_OPTI_20261217.md           DP1/batch1/K=5 vs K=3 对比报告
│   ├── RESULT_DP2_B4_K3_OFFICIAL_VS_OPTI_20261217.md DP2/batch4/K=3 两臂一致对比报告
│   └── background/                   任务书、诊断指南/流程与诊断产物包
├── patches/
│   ├── 01_pr1_frspec_vllm_qwen3_5_mtp.patch
│   └── 02_pr1_pr3_vllm_ascend.patch
├── source_overlay/                   修改后的完整源码（保持原仓库相对路径）
├── scripts/                          服务启动、A/B 压测、结果汇总、单测、NPU 清场脚本
├── configs/                          DP2/batch4 场景配置与背景诊断场景配置
├── pr1_frspec/                       词表构建/校验脚本、语料、词表 .pt 文件
├── reports/                          汇总报告、CSV、原始 AISBench 结果（raw / raw_dp2_b4_k3）
├── logs/                             服务端 / AISBench / 正确性测试日志
└── data/                             prepared 工件压缩包（manifest/analysis/full/requests）
```

## 3. 代码修改与回滚
修改基于以下运行时源码树：
- `vllm`：`/vllm-workspace/vllm`（v0.30.0，commit `ced6857`）
- `vllm-ascend`：`/vllm-workspace/vllm-ascend`（`0.30.1.dev61+gf793d4821`，commit `f793d4821`）

涉及文件（完整修改后版本见 `source_overlay/`）：
1. `vllm/vllm/model_executor/models/qwen3_5_mtp.py`
2. `vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp/speculator.py`
3. `vllm-ascend/vllm_ascend/ops/gdn.py`
4. `vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py`

应用补丁：
```bash
cd /vllm-workspace/vllm
git apply <project_root>/patches/01_pr1_frspec_vllm_qwen3_5_mtp.patch
cd /vllm-workspace/vllm-ascend
git apply <project_root>/patches/02_pr1_pr3_vllm_ascend.patch
```
回滚：`git apply -R <patch>`，或将 `VLLM_MTP_FRSPEC_VOCAB_PATH=""`、
`VLLM_ASCEND_GDN_FAST_FRONT=0` 即可在运行时退回 official 行为，无需改代码。

## 4. 运行与测试
> 归档脚本保留了本次实测时的绝对路径（默认项目根为
> `/home/s00910136/megaffn_opti`，模型/环境路径见 `scripts/server_tp1_opti.sh`）。
> 若在新目录运行，请修改脚本中的 `REPO/OUT` 与 `source .../native_QMAQ_C1a/scripts/env.sh` 路径。

复现流程：
```bash
# 1) 词表构建/校验（CPU）
gzip -dc pr1_frspec/corpus/corpus_train.txt.gz > /tmp/corpus_train.txt
python3 pr1_frspec/build_frspec_vocab.py \
  --model /mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master \
  --corpus /tmp/corpus_train.txt --sizes 32768 65536 \
  --out-dir pr1_frspec/vocab
python3 pr1_frspec/validate_frspec_vocab.py \
  --model /mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master \
  --vocab pr1_frspec/vocab/frspec_vocab_32768.pt \
          pr1_frspec/vocab/frspec_vocab_65536.pt \
  --val-jsonl pr1_frspec/corpus/real_diverse_100.jsonl

# 2) PR-3B GDN gating 单测（NPU6）
ASCEND_RT_VISIBLE_DEVICES=6 python3 scripts/test_gdn_fast_front.py

# 3) DP1/batch1 K=3 vs K=5+FRSpec32K+GDN 对比（NPU6）
bash scripts/cleanup_npu.sh 6
bash scripts/run_ab_compare.sh 6 "official opti"
python3 scripts/collect_ab_compare.py
python3 scripts/compare_correctness.py

# 4) DP2/batch4 K=3 两臂一致对比（NPU6+NPU7）
bash scripts/cleanup_npu.sh 6,7
bash scripts/run_ab_compare_dp2_b4_k3.sh 6,7 2 "official opti"
python3 scripts/collect_ab_compare.py --raw-dir reports/raw_dp2_b4_k3 \
  --out-prefix dp2_b4_k3_ --title "DP2 batch4 K=3 official vs opti"
python3 scripts/compare_correctness.py --raw-dir reports/raw_dp2_b4_k3 \
  --out-report reports/correctness_t0_dp2_b4_k3_report.md
```
准备 DP2/batch4 场景（若需重建）：
```bash
PYTHONPATH=/home/s00910136/megaffn_opti/benchmark/plugins/prefix_cache \
python3 -m ais_bench_prefix_cache.cli prepare --mode text \
  --scenario configs/scenario_dp2_b4_64k_30.json
# 同上执行 configs/scenario_dp2_b4_128k_30.json
```

## 5. 注意事项
- `scripts/cleanup_npu.sh` 只结束本容器可见的 `vllm serve` 进程树，不触碰其他容器进程；共享卡环境禁止使用 `pkill -f "vllm serve"` 全局匹配。
- DP2/batch4 对比场景使用从已有 prepared prompt 提取的 87 条 GSM8K 问题重建语料
  （原 `/home/s00910136/vllm/benchmark/ais_bench/datasets/gsm8k/test.jsonl` 在当前容器已不存在）；
  两份报告的单次 session 未做 ABBA 交错，绝对数值存在运行间波动。
