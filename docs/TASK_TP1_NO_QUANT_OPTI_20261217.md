# Qwen3.8-27B（TP=1，无量化改动）端到端性能优化实施任务书

> **版本**: v1.0（2026-12-17）  
> **目标模型**: `Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，W8A8 MXFP8，64 层 = 48 GDN + 16 Full Attention，1 层 `mtp.layers.0`，`H=5120`，`I=17408`，`V=248320`，`lm_head` 保持 BF16）  
> **实测基线环境**: Ascend950DT（单卡 96 GiB 对称 HBM，28 AIC / 56 AIV，4000 MHz，实测持续权重带宽 `3.18 TB/s`），CANN `9.2.1`，Python `3.12.16`，`vLLM 0.30.0 (ced6857)`，`vllm-ascend 0.30.1.dev61+gf793d4821`，`fla_npu 26.9.1`（注：文内同步标注 `vLLM 0.34.0 / vllm-ascend 0.19.1rc2` 路径差异）  
> **依据文档**: `TEST_PROCEDURE_TP1_NO_QUANT_DIAG_20261216.md` 与 `diag_tp1_20261216_bundle/` 全量实测结果（2026-12-17）

---

## 1. 硬约束、目标与已关闭路径

### 1.1 四条不可突破的硬约束

1. **并行拓扑固定 `TP = 1`**：所有改动必须在单卡 `TP = 1` 下生效，不引入跨卡张量切分。
2. **零低精度量化改动**：不引入 MXFP4、INT4 或 KV 量化改动，且 **`lm_head` 严格保持 BF16**（不将其量化为 W8A8 MXFP8）。
3. **部署形态保持单池同构**：不允许 8 卡异构 PD 分离，多副本仅允许同构 `DP` 部署（可在网关侧启用 Prefix-Aware 路由）。
4. **核心验收指标**：低并发 **PC90 TPOT**（64K / 128K，DP1/DP2）与 **长上下文 TTFT**（128K PC90 后缀预填充 + 64K 非 PC 全量预填充），同时保持 GSM8K 200 题 5-shot 与真实多样语料无退化。

### 1.2 已证伪或已关闭路径（本任务书不再投入）

| 方向 | 证伪/关闭依据 | 来源证据 |
| :--- | :--- | :--- |
| 低 M FFN `QMAQ_C1a` 融合 | M=4 下较 3-op 慢 +2% ~ +4.6%，受限于权重流带宽与尾部收尾 | `12_12_rethink`、`RESULT_SCHEME_A_FINAL.md` |
| Scheme A PR-2（FFN Norm+Quant） | 官方图已内置 81 次/step `AddRmsNormDynamicMxQuant`，PR-2 为 1:1 替换 | `RESULT_SCHEME_A_FINAL.md` |
| Scheme A PR-3（QMM2 Stream-K）与 Scheme B（K2-Split MegaFFN） | 20 核已吃满单卡带宽，Split-K 引发 FixPipe/Reduce 额外开销，实测慢 5.8% ~ 8.3% | `RESULT_SCHEME_A_FINAL.md` |
| Full Attention QFA「仅用 4 核」假说 | 实测 64K/128K Decode `QuantFlashAttn` 的 `Blk = 28.0`，已打满全部 28 AIC | `02b_decode_64k_m4_top35.txt`、`02b_decode_128k_m4_top35.txt` |
| DP2 跨卡同步为主要 Decode 瓶颈假说 | 64K PC90 实测 DP1 ITL `19.7 ms` vs DP2 ITL `20.5 ms`，差值仅 `+0.80 ms`（低于 `1.5 ms` 阈值） | `02a_dp1_vs_dp2_itl.txt` |
| Prefill 阶段跳过 `mtp.layers.0` 假说 | MTP 层含独立 Full Attention KV Cache，跳过会导致 Decode 阶段 Draft 注意力缺失上下文 | 源码确认 `qwen3_5_mtp.py` |

> **保留基线增益**：已验证的 Scheme A `PR-1`（低 M 3-op `SwigluMxQuant`，M=4 核级实测 `-0.199 ms/step`，逐字节一致）默认保持启用。

---

## 2. 实测瓶颈账本与物理收益上限

所有数字均标明状态：`[已实测]` 来自 `diag_tp1_20261216_bundle`；`[源码确认]` 来自导出的 v0.30/v0.34 源码；`[推断]` 为基于实测公式的工程估算；`[待测]` 需在对应 PR 门禁中验证。

### 2.1 Decode 64K / 128K M=4 时间账本（`K=3` 基线，`[已实测]`）

来自 `02b_decode_64k_m4_top35.txt` 与 `02b_decode_128k_m4_top35.txt`（NPU6，DP1，batch=1，MTP3，100 decode steps 均值）：

| 耗时构成 | 64K M=4 (ms/step) | 占 Wall 比例 | 128K M=4 (ms/step) | 可否在硬约束内优化 | 对应 PR |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Step Wall 总时间 | **20.73** | 100.0% | **21.63** | - | - |
| Step Kernel 总时间 | **18.91** | 91.2% | **19.92** | - | - |
| **Host / Graph Gap（Wall - Kernel）** | **1.82** | **8.8%** | **1.71** | **可优化**（`VLLM_USE_FASTOKENS=0` + Host 调度） | **PR-4** |
| **Draft `lm_head` BF16（3 次 M=1）** | **2.35** | **11.3%** | **2.36** | **大幅优化**（无损 BF16 FR-Spec 短表） | **PR-1** |
| Target `lm_head` BF16（1 次 M=4） | 0.80 | 3.9% | 0.80 | 硬约束保持 BF16 全词表 | 不改 |
| 主干权重 QMM（FFN + Attn + GDN qkvz/out） | ~10.89 | 52.5% | ~10.89 | 已达 `3.18 TB/s` 物理带宽上限（不量化不可缩） | 不改 |
| `QuantFlashAttn`（M=4 + M=1，`Blk=28`） | 1.42 | 6.9% | 2.40 | CANN 闭源核，已满 28 AIC | 不改 |
| **GDN `fused_gdn_gating_kernel`（48 次，56 核空转）** | **0.60** | **2.9%** | **0.60** | **大幅优化**（Triton 网格与分块重写） | **PR-3B** |
| **352 次/step `Slice` 碎片** | **0.93** | **4.5%** | **0.93** | **可优化**（`96×(4,96)` 随 PR-3B 消除；其余入 PR-4） | **PR-3B / PR-4** |
| **GDN 输入未融合 Norm+Quant（48 AddRmsNorm + 96 Quant）** | **0.48** | **2.3%** | **0.48** | **可优化**（融合为 48 次单次 Norm+Quant） | **PR-3C / PR-3D** |
| **GDN `in_proj_ba` 小 QMM（48 次，`Blk=3.0`）** | **0.28** | **1.4%** | **0.28** | **可优化**（TP=1 下与 `in_proj_qkvz` 合并） | **PR-3D** |
| **FFN `SwiGlu` + `DynamicMxQuant(4,17408)`** | **0.48** | **2.3%** | **0.48** | **已验证**（启用既有 PR-1 `SwigluMxQuant` 省 `0.20 ms`） | 基线开启 |
| **GDN `ZerosLike(4,48,128)`（48 次）** | **0.12** | **0.6%** | **0.12** | **可优化**（改为 `empty` + 仅尾部 padding 清零） | **PR-3A** |
| AICPU `QuantFlashAttnMetadata` + `Cummax` | 0.25 | 1.2% | 0.25 | **可排查优化** | **PR-4** |
| 其余（`l2norm_fwd`、`layer_norm`、`Add`、GDN recurrent 等） | ~0.31 | 1.5% | ~0.32 | 小项次优 | 暂不投入 |

### 2.2 MTP 深度与 Draft FR-Spec 实测数据（`[已实测]`）

1. **MTP 深度扫描**（`04a_mtp_sweep.csv`，NPU6 DP1，batch=1，`cudagraph_capture_sizes` 含 `1..6`）：

| 场景 | K | TPOT (ms) | 相对 K=3 | ITL (ms) | Output (tok/s) | 接受率 | 平均接受长度 | TTFT (ms) |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K PC90 (`hit=89.06%`) | 1 | 9.0 | +80.0% | 18.0 | 96.6 | 99.5% | 1.995 | 1317.8 |
| 64K PC90 (`hit=89.06%`) | 2 | 6.1 | +22.0% | 18.2 | 135.6 | 99.3% | 2.986 | 1304.2 |
| **64K PC90（基线）** | **3** | **5.0** | **0.0%** | **19.7** | **159.9** | **99.0%** | **3.971** | **1310.4** |
| 64K PC90 | 4 | 4.3 | -14.0% | 20.9 | 180.4 | 98.3% | 4.931 | 1309.7 |
| **64K PC90** | **5** | **3.8** | **-24.0%** | **22.3** | **195.7** | **97.0%** | **5.851** | **1305.9** |
| **128K PC90（基线）** | **3** | **5.3** | **0.0%** | **21.1** | **117.3** | **99.3%** | **3.980** | **3267.3** |
| 128K PC90 | 4 | 4.5 | -15.1% | 22.3 | 129.9 | 98.7% | 4.949 | 3264.6 |
| **128K PC90** | **5** | **4.1** | **-22.6%** | **24.0** | **136.8** | **97.5%** | **5.874** | **3268.2** |

2. **Draft `lm_head` BF16 短表冷 L2 微基准**（`04b_lm_head_frspec_bench.txt`，NPU6，`M=1`，零量化）：

| 短表词表大小 `V` | 单次 `M=1` 耗时 | 相对 248K 加速 | `K=3` Draft 节省 | `K=5` Draft 节省 | 额外 BF16 显存 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `248,320`（基线全表） | `800.0 us` | 1.0× | 0.00 ms | 0.00 ms | 0 MB |
| `65,536` | `223.7 us` | 3.6× | `-1.73 ms` | `-2.88 ms` | 671 MB |
| **`32,768`（主推）** | **`120.5 us`** | **6.6×** | **`-2.04 ms`** | **`-3.40 ms`** | **336 MB** |
| `16,384` | `67.7 us` | 11.8× | `-2.20 ms` | `-3.66 ms` | 168 MB |

> **关键数学结论（为什么 `K=5 + FR-Spec 32K` 在任意接受率下严格占优）**`[推断]`：  
> 实测 `K=3 -> K=5` 每增加 1 步 Draft 仅增加 `1.30 ms` ITL（`0.80 ms` BF16 `lm_head` + `~0.45 ms` 1 层 MTP + `~0.05 ms` Target verify M 增量，`22.3 - 19.7 = 2.6 ms` 精确吻合）。启用 Draft FR-Spec `V=32,768` 后，5 步 Draft 总共节省 `3.40 ms`，将 `K=5` 的 64K ITL 从 `22.3 ms` 拉低至 **`~18.9 ms`**（比基线 `K=3` 的 `19.7 ms` 还要快 `0.8 ms`）。即使在真实多样语料接受率降到 `80%`（期望长度 `3.69` vs `K=3` 的 `2.95`）甚至 `50%` 时，因为 `ITL(K=5+FR-Spec) < ITL(K=3)` 且 `E[len](K=5) > E[len](K=3)`，只要短表覆盖率保证接受率损失 `< 3%`，**`K=5 + FR-Spec` 在全接受率区间严格优于 `K=3` 基线**。

### 2.3 Prefill 64K 非 PC 与 128K PC90 后缀时间账本（`[已实测]`）

来自 `03a_prefill_64k_top35.txt` 与 `03b_prefill_128k_pc90_suffix_top35.txt`：

| 场景 | Wall 总耗时 | Kernel 总耗时 | Host Gap | 核心结构发现 | 预期优化空间 |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **128K PC90 后缀预填充** | **4,298 ms** | 3,465 ms | **598.5 ms (14.7%)** | 共享前缀 `118,784` 仅命中 `114,688`（`87.5%`），尾段丢失 **2 个 `2048` block = `4,096` tokens**，被迫拆成 `4096 + 12288` 两段 chunk；仅多余的 `4096` chunk 消耗 `QFA 420 ms + QMM ~360 ms + Gap ~250 ms ≈ 1.03 s`（占 TTFT **24%**） | **PR-2 预期降 `-0.9 ~ -1.2 s`（`-21% ~ -28%`）** `[推断]` |
| **64K 非 PC 全量预填充** | **9,143 ms** | 8,651 ms | 366.0 ms (4.1%) | `QMM 60.8%` + `QFA 20.7%` + `fla_npu GDN chunk 7.8%` 合计 `89.3%` 为计算密集核；其余 `10.7%` 为 `SwiGlu+Quant (2.7%)`、Host Gap (`4.1%`)、Norm/Quant/Slice/ZerosLike (`~3.0%`) | 物理天花板约 **`-5% ~ -9%`（`-450 ~ -800 ms`）**（PR-2/3/4 叠加 + `npu_chunk_gated_delta_rule` A/B） `[推断]` |

### 2.4 各 PR 预期收益总览（64K / 128K 单卡 TP=1 口径）

| PR | 优先级 | 改动对象 | PC90 TPOT 预期收益 | 128K PC90 TTFT 预期收益 | 64K 非 PC TTFT 预期收益 | Review-Gated |
| :--- | :-: | :--- | :--- | :--- | :--- | :-: |
| **Phase 0** | 前置 | 基线固定、清场脚本、真实接受率评测 | 消除测试噪声 | 消除测试噪声 | 消除测试噪声 | 否 |
| **PR-1** | **P0** | MTP `K=4/5` + Draft BF16 FR-Spec (`32K/64K`) | **`-30% ~ -36%`**（`5.0 -> 3.2~3.5 ms`） | 中性（±1%） | 中性（±1%） | **是**（精度/接受率） |
| **PR-2** | **P0** | 修复 2-Block (`4096`) 缓存回退 + Prefill Gap + GDN Prefill A/B | 中性 | **`-20% ~ -28%`**（`4.3 -> 3.1~3.4 s`） | `-2% ~ -5%`（视 chunk 与 GDN A/B） | **是**（状态正确性） |
| **PR-3** | **P1** | GDN 四件套（`ZerosLike` + `gating` Triton + NormQuant 共享 + `in_proj_ba` 合并）+ 保留 `SwigluMxQuant` | **`-5% ~ -7%`**（`-1.0 ~ -1.4 ms/step` ITL） | `-1% ~ -2%` | `-1.5% ~ -2.5%` | **PR-3D 是**（权重拼接） |
| **PR-4** | **P1** | `1.82 ms` Decode Host Gap / `fastokens` / AICPU + GDN 剩余 `Slice` 清理 | **`-4% ~ -8%`**（`-0.9 ~ -1.6 ms/step` ITL） | `-2% ~ -4%` | `-1% ~ -2%` | 否 |
| **合计（叠加）** | - | **PR-1 + PR-2 + PR-3 + PR-4** | **`-38% ~ -45%`**（64K PC90 `5.0 -> ~2.7~3.1 ms`）`[推断]` | **`-23% ~ -32%`**（`4.3 -> ~2.9~3.3 s`）`[推断]` | **`-5% ~ -9%`**（`9.1 -> ~8.3~8.7 s`）`[推断]` | Phase 5 签收 |

---

## 3. 依赖图与阶段排期

```mermaid
flowchart LR
    P0["Phase 0: 基准夹具与真实语料评测"] --> PR1["PR-1 (P0): MTP K=4/5 + Draft FR-Spec"]
    P0 --> PR2["PR-2 (P0): 修复4096缓存回退与Prefill Gap"]
    P0 --> PR3A["PR-3A/3B/3C (P1): ZerosLike + Gating Triton + NormQuant共享"]
    PR3A --> PR3D["PR-3D (P1): TP=1 合并 in_proj_qkvz+ba"]
    PR3D --> PR4["PR-4 (P1): Decode Host Gap + 剩余Slice清理"]
    PR1 --> P5["Phase 5: 全量组合 ABBA 与精度签收"]
    PR2 --> P5
    PR4 --> P5
```

- **并行策略**：Phase 0 完成后，**PR-1**（MTP/Speculator）、**PR-2**（Prefix Cache/Prefill）与 **PR-3A/3B/3C**（GDN Kernel）互相完全解耦，可三人并行或按 P0 -> P1 顺序推进。
- **Review-Gated 节点**：PR-1（验收真实多样语料接受率与 GSM8K）、PR-2（验收跨 chunk GDN 状态恢复逐 token 精度）、PR-3D（验收合并权重前后逐层输出 cos `>= 0.99999`）必须通过人工复核后方可并入主分支。

---

## 4. Phase 0：基准夹具与环境锁定（0.5 天）

### 4.1 必须修复的 4 项测试工程缺陷

1. **容器版本隔离**：实测显示主机间存在 `vLLM 0.30.0` 与 `vLLM 0.34.0` 两套容器。本任务书所有实验必须绑定同一镜像与同一对对称卡（优先 `NPU6` 做 DP1、`NPU6+7` 做 DP2，均为 Ascend950DT 96 GiB；严禁将 NPU4/5 与 NPU0/2/3 数据混比）。
2. **Session 间强制清场**：12-14 测试因前序进程残留显存导致 64K/128K PC90 启动 OOM。每次起服前强制检查 `npu-smi`，显存占用超 `1 GiB` 即 `pkill -9` 并等待释放。
3. **统一启动参数模板**：固定 `--max-model-len 153600`、`--max-num-batched-tokens 16384`、`--gpu-memory-utilization 0.85`、`--enable-prefix-caching`、`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32]}'`（关键：`1..6` 全部显式捕获，避免 `K=4/5` 发生 padding 跃变或回退 eager）。
4. **补充真实多样语料接受率测试集**：PC90 合成共享前缀的 MTP 接受率高达 `97% ~ 99%`，会掩盖短表 OOV 对真实业务的影响。必须建立一套 100 条真实混合提示词（中文问答 30 + 代码生成 30 + 英文推理/GSM8K 40，输出 256 tokens）作为每次 PR-1 迭代的必测集。

### 4.2 Phase 0 远程辅助脚本（保存到 `/home/s00910136/megaffn_opti/tp1_opti/common/cleanup_npu.sh`）

```bash
#!/usr/bin/env bash
set -euo pipefail
DEVICES="${1:-6,7}"
pkill -9 -f "vllm serve|vllm.entrypoints|VLLM::EngineCore" 2>/dev/null || true
sleep 3
for i in $(seq 1 20); do
    BUSY=$(npu-smi info | grep -E "python|vllm" || true)
    if [[ -z "$BUSY" ]]; then
        echo "[OK] NPU devices ${DEVICES} clean after ${i} checks."
        exit 0
    fi
    sleep 2
done
echo "[ERR] Residual NPU processes still alive:"
npu-smi info
exit 1
```

### 4.3 Phase 0 Go/No-Go 门禁

- 连续跑 2 轮基线（`K=3`，DP1 `NPU6`）：64K PC90 TPOT 稳定在 `5.0 ± 0.1 ms`，128K PC90 TTFT 稳定在 `4.30 ± 0.10 s`，64K 非 PC TTFT 稳定在 `9.14 ± 0.15 s`。
- 明确记录当前 `SwigluMxQuant`（既有 Scheme A PR-1）开启后的基线数字，作为后续 PR-1..PR-4 统一对照基线 `B0`。

---

## 5. PR-1（P0）：MTP 深度 `K=4/5` + Draft 侧无损 BF16 FR-Spec（2 ~ 3 天）

### 5.1 技术原理与边界

- **无量化改动**：Target 模型的 `lm_head`（`[248320, 5120]` BF16）完全不动；Draft 侧仅保留一张词表子集 BF16 权重 `W_short = lm_head.weight[shortlist_ids]`（`[V_short, 5120]` BF16，`V_short = 32,768` 仅占 `336 MB`，`65,536` 仅占 `671 MB`）。
- **数学无损**：Draft 仅提出候选 token，所有候选 token 均由 Target 模型的全词表 `248,320` BF16 `lm_head` 执行标准投机验证（拒绝采样 / 贪心精确校验）。若目标 token 不在短表内，该步 Draft token 会被 Target 拒绝，随后由 Target 的真实分布补出，**输出分布与全词表基线严格同分布**（T=0 贪心逐 token 严格一致）。
- **预期收益**：64K PC90 TPOT 从 `5.0 ms` 降至 **`3.2 ~ 3.5 ms`（`-30% ~ -36%`）**；128K PC90 TPOT 从 `5.3 ms` 降至 **`3.4 ~ 3.7 ms`（`-30% ~ -36%`）** `[推断]`。

### 5.2 源码定位与修改点

| 版本 | 关键文件与行号 `[源码确认]` | 作用与修改方式 |
| :--- | :--- | :--- |
| v0.30 / v0.34 通用 | `vllm/model_executor/models/qwen3_5_mtp.py:240-316` | `Qwen3_5MTP.__init__`、`compute_logits`、`get_top_tokens`；在权重加载后（`load_weights` 末尾或首次 forward 前）构造 `self.frspec_weight`（BF16 连续切片）与 `self.frspec_d2t`（`int64` 映射表） |
| v0.30 / v0.34 检查点 | `vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py:179-186` 与 `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` | 检查 `draft_id_to_target_id`（vLLM 已为 EAGLE3 内置 `d2t` 映射机制！）是否可直接被 `AscendMTPSpeculator` 复用；若 MTP speculator 的采样层未读 `draft_id_to_target_id`，则在 `Qwen3_5MTP` + speculator `sample_draft` 处对 argmax/gumbel 输出的局部 id 做一次 `d2t[local_ids]` 查表 |

> **关键实现注意（ACL FULL Graph 兼容）**：
> 1. `self.frspec_weight` 与 `self.frspec_d2t` 必须在 `load_weights` 完成后、Graph Capture 之前初始化并常驻 NPU，避免捕获期间发生动态切片。
> 2. `compute_logits` 返回 `[M, V_short]` BF16 logits，后续 `argmax` / `gumbel_sample` 直接在 `V_short` 维度上执行（连采样算子耗时也缩小 `7.6×`！），随后一步 `d2t.index_select(0, local_token_ids)`（单个 `< 2 us` 的 Gather）映射回 `0..248319` 的真实 token id，无缝对接 `embed_tokens(input_ids)` 进行下一步 Draft。
> 3. **严禁**把 `[M, V_short]` scatter 回 `[M, 248320]`（那会白白读写 248K 张量并拖慢采样）。

### 5.3 Step 1.1：离线高频词表构建脚本

保存到 `/home/s00910136/megaffn_opti/tp1_opti/pr1_frspec/build_frspec_vocab.py`：

```python
import argparse, json
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", nargs="+", required=True, help="JSONL/TXT 语料路径（混入中文/英文/代码/GSM8K/PC90）")
    ap.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    vocab_size = getattr(tok, "vocab_size", len(tok))
    cnt = Counter()
    total_tokens = 0

    for p in args.corpus:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if p.endswith(".jsonl"):
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("prompt") or obj.get("response") or str(obj)
                else:
                    text = line
                ids = tok.encode(text, add_special_tokens=False)
                cnt.update(ids)
                total_tokens += len(ids)

    # 强制保留特殊 token 与基础 ASCII/单字节 token（前 256 + special_ids）
    must_keep = set(tok.all_special_ids)
    must_keep.update(range(min(256, vocab_size)))
    must_keep = {i for i in must_keep if 0 <= i < vocab_size}

    ranked = [tid for tid, _ in cnt.most_common() if 0 <= tid < vocab_size and tid not in must_keep]
    # 词频不足时用低 ID 补齐（BPE 合并越早 ID 越低，天然高频）
    seen = set(must_keep) | set(ranked)
    fallback = [i for i in range(vocab_size) if i not in seen]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sz in args.sizes:
        selected = sorted(list(must_keep))
        need = sz - len(selected)
        selected.extend((ranked + fallback)[:need])
        assert len(selected) == sz
        sel_set = set(selected)
        covered = sum(v for k, v in cnt.items() if k in sel_set)
        cov_ratio = covered / max(total_tokens, 1)
        t = torch.tensor(selected, dtype=torch.int64)
        out_path = out_dir / f"frspec_vocab_{sz}.pt"
        torch.save({"shortlist_ids": t, "vocab_size": vocab_size, "coverage": cov_ratio}, out_path)
        print(f"[OK] Saved {out_path} | size={sz} | corpus_tokens={total_tokens} | coverage={cov_ratio:.4%}")

if __name__ == "__main__":
    main()
```

**词表覆盖率硬门槛**：在留出的验证集（真实多样语料 + GSM8K，不能与统计语料重叠）上，`V=32,768` 覆盖率须 `>= 96.5%`，`V=65,536` 覆盖率须 `>= 98.5%`。

### 5.4 Step 1.2：Draft FR-Spec 挂载方案（环境变量可控，一键回退）

1. 在远程容器先执行 1 分钟核对，确认当前 v0.30 的 MTP speculator 采样函数名：
   ```bash
   grep -rn "compute_logits\|draft_id_to_target_id\|get_top_tokens" \
     /vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/ \
     /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/
   ```
2. 通过环境变量 `VLLM_MTP_FRSPEC_VOCAB_PATH=/path/to/frspec_vocab_32768.pt` 控制开关（未设置或为空时 100% 走官方全词表路径）：
   - 在 `Qwen3_5MTP.load_weights` 末尾读取 `shortlist_ids`（`int64`），注册缓冲 `self.register_buffer("draft_id_to_target_id", shortlist_ids.to(device), persistent=False)`，并切片 `self.frspec_weight = nn.Parameter(self.lm_head.weight.data[shortlist_ids].contiguous(), requires_grad=False)`（不修改原 `self.lm_head.weight`，防止 target 侧若发生权重共享被误切；同时核实 `self.lm_head.weight.data_ptr()` 与 target `lm_head.weight.data_ptr()` 是否相同，确保零污染）。
   - 在 `Qwen3_5MTP.compute_logits` 中：启用 FR-Spec 时直接返回 `F.linear(hidden_states, self.frspec_weight)`（`[M, V_short]` BF16）。
   - 在 MTP speculator 采样返回 `draft_token_ids` 之后（若基类仅对 `self.method == "eagle3"` 启用 `d2t`，将判断放宽为 `getattr(self.model, "draft_id_to_target_id", None) is not None`），执行 `draft_token_ids = d2t[draft_token_ids]`。
   - 若 v0.30 中 `Qwen3_5MTP` 走 `LocalArgmaxMixin.get_top_tokens`，同步重写 `get_top_tokens` 使用 `self.frspec_weight` 并以 `d2t[local_argmax]` 返回全局 token id。

### 5.5 PR-1 验证矩阵与门禁（Review-Gated）

| 门禁类型 | 测试项 | 通过标准 | 失败处置 |
| :--- | :--- | :--- | :--- |
| 单元测试 | `M=1,2,4` 对比全词表 vs FR-Spec（T=0 贪心）：当全词表 top-1 在短表内时，Draft 输出 id 100% 一致；构造 OOV 场景确认 Target 正确拒绝且最终生成序列逐 token 与基线一致 | 100% PASS | 阻断合入 |
| Graph Smoke | `K=3/4/5` + `FULL_DECODE_ONLY` + `cudagraph_capture_sizes=[1,2,3,4,5,6,8,16]` 起服无报错，op_summary 确认 Draft `MatMulV3` 形状为 `(1, 5120) x (5120, 32768)` 且耗时 `<= 140 us` | 实测确认 | 检查 `frspec_weight` 连续性与对齐 |
| 精度门禁 | GSM8K 200 题 5-shot T=0（基线 `K=3` vs `K=5 + FR-Spec 32K`） | 准确率差 `<= 0.5 pp`（最多差 1 题）且输出逐 token 高度一致 | 切 `V=65,536` 复测 |
| 真实语料门禁 | 100 条真实混合提示词（非 PC90）：对比 `K=3` 基线 vs `K=4/5 + FR-Spec (32K / 64K)` | 真实语料 TPOT **必须优于 `K=3` 基线**（目标 `-15% ~ -25%`） | 若 `32K` 覆盖不足改用 `64K`；若 `K=5` 在低接受率劣化则默认选 `K=4` |
| PC90 ABBA 门禁 | 64K & 128K PC90（NPU6 DP1 & NPU6+7 DP2，ABBA 4 sessions） | 64K PC90 TPOT `<= 3.6 ms`（`-28%+`），128K PC90 TPOT `<= 3.8 ms`（`-28%+`），TTFT 波动 `<= ±1.5%` | 不达标则调优 `V` 与 `K` 组合 |

---

## 6. PR-2（P0）：修复 128K PC90 2-Block (`4096`-token) 缓存回退与 Prefill `598 ms` Gap（2 ~ 3 天）

### 6.1 实测问题与源码根因定位

- **实测现象**（`03b_prefill_128k_pc90_suffix_top35.txt`）：共享前缀 `118,784` tokens（`58 × 2048`），warmup 预填充了 `120,832` tokens（`59 × 2048`），但后续 PC90 请求仅命中 `114,688` tokens（`56 × 2048`，命中率 `87.5%`），多算了一个 `4,096`-token chunk（`4096 + 12288` 两段），白白消耗 **`~1.03 s`**（`QFA 420.4 ms` + `QMM ~360 ms` + 额外 chunk host gap `~250 ms`）。同时整个后缀预填充的 Host Gap 高达 **`598.5 ms (14.7%)`**。
- **源码根因指针**（`01_vllm_source_dump_current_v030.txt:168-176` `[源码确认]`）：
  - `vllm/v1/kv_cache_interface.py:1098-1099`：`checkpoint_col = cdiv(query_end, mamba_block_size) - 2`。该公式在 hybrid GDN 块大小 `mamba_block_size = 2048` 时，无条件放弃了尾段 1~2 个完整对齐块的 checkpoint 持久化，导致热前缀最后 `4,096` tokens 无法命中。
  - 同时，对照容器（v0.34）的 `vllm_ascend/ops/gdn_checkpoint.py` `[源码确认]` 已引入 `gdn_internal_prefill_checkpoints`（按 `GDN_CHECKPOINT_ALIGNMENT = 64` 粒度在 chunked prefill 内部导出对齐块的 GDN SSM/conv state），彻底消除该损失。

### 6.2 Step 2.1：只读诊断确认（1 小时，先定因再动手）

在远程 v0.30 容器中检查以下三处代码并采集一次 128K PC90 的 scheduler/block 命中日志：

```bash
# 1. 查看 v0.30 checkpoint_col 与 mamba_cache_mode 实现
nl -ba /vllm-workspace/vllm/vllm/v1/kv_cache_interface.py | sed -n '1075,1135p'
nl -ba /vllm-workspace/vllm/vllm/v1/attention/backends/mamba_attn.py | sed -n '405,460p'
grep -rn "mamba_cache_mode\|checkpoint_col\|mamba_block_size" \
  /vllm-workspace/vllm/vllm/v1/core/kv_cache_manager.py \
  /vllm-workspace/vllm/vllm/v1/core/single_type_kv_cache_manager.py

# 2. 检查当前启动参数中 mamba_cache_mode 默认值（align vs all）
python3 -c "from vllm.config import CacheConfig; print(CacheConfig().mamba_cache_mode)"
```

同时临时加一条 debug 日志打印 warmup 请求与 PC90 请求的 `num_computed_tokens`、`num_tokens_to_schedule`、`mamba_block_size`、`checkpoint_col`，精确确认丢失的 `4,096` tokens 源于：
- **分支 A**：`mamba_cache_mode == "align"` 仅在请求首次对齐点写 1 个 checkpoint，且 `checkpoint_col = cdiv(query_end, mamba_block_size) - 2` 少写了第 57/58 块；
- **分支 B**：`mamba_cache_mode == "all"` 已开启，但因 `cdiv(query_end, mamba_block_size) - 2` 或 chunked prefill 仅在最后 1 个 chunk 写最终 state 而未在中间 `2048` 边界写内部 checkpoint。

### 6.3 Step 2.2：修复 2-Block 丢失（按诊断分支二选一）

- **若为分支 A（`mamba_cache_mode` 配置/单点保存）**：
  1. 先直接测试启动参数 `--mamba-cache-mode all`（零代码改动！观察是否把命中从 `114,688` 提到 `118,784` 以及显存增量：每 2048 tokens 增加 1 份 48 层 GDN state，约 `48 × (48×128×128×2B + conv) ≈ 75 MB / 2048 tokens`，128K 共约 `4.7 GB`，96 GiB 卡完全充裕）。
  2. 检查 `checkpoint_col = cdiv(query_end, mamba_block_size) - 2` 为何减 2（通常减 1 是保留当前未满块，再减 1 是为投机解码预留 1 块缓冲或防覆盖）；确认对已完整填充的共享前缀块，允许 checkpoint 写到 `query_end // mamba_block_size - 1`（即最后一个完整 2048 块，把 `114,688 -> 118,784` 补齐！）。
- **若为分支 B（需回移 chunk 内中间 checkpoint）**：
  - 将 v0.34 的 `vllm_ascend/ops/gdn_checkpoint.py` 与 `vllm_ascend/ops/gdn.py` 的 `gdn_internal_prefill_checkpoints` 机制回移到 v0.30（或直接评估升级到已内置该特性的 `vllm-ascend` 版本是否可行）。

### 6.4 Step 2.3：拆解 `598.5 ms (14.7%)` Prefill Host Gap 与 `max_num_batched_tokens` 扫描

1. 对 128K PC90 后缀预填充抓取 1 次 **Python cProfile + `torch.profiler` Host Timeline**（只抓后缀请求，避免 20 GB 巨文件），将 `598.5 ms` 按函数拆账到：`prefix cache hash / radix lookup`、`Mamba/GDN state copy (batch_memcpy)`、`Attention metadata build (QuantFlashAttnMetadata)`、`block table CPU->NPU copy`、`chunk 间调度空洞`。
2. 修复 `4096` 缓存丢失后，后缀从 `4096 + 12288`（2 chunks）坍缩为 `12288`（1 chunk），实测观察 Host Gap 是否同步减半（`~598 ms -> ~250-300 ms`）。对剩余的 Host 热点针对性消除。
3. **64K 非 PC Full Prefill 扫描**：在 `NPU6` 上测试 `--max-num-batched-tokens` = `16384`（基线，4 chunks）vs `24576`（3 chunks）vs `32768`（2 chunks），记录 64K TTFT 与峰值显存（防止重现 12-14 的 `fla_npu` 分配失败）。

### 6.5 Step 2.4：30 分钟 A/B Spike（`fla_npu` vs CANN 原生 `npu_chunk_gated_delta_rule`）

`03a_prefill_64k_top35.txt` 实测 `fla_npu` GDN chunk 占 64K 非 PC 预填充 **`710 ms (7.8%)`**。源码 `vllm_ascend/ops/gdn.py:287-341` 显示仓库已自带 CANN 原生 `torch_npu.npu_chunk_gated_delta_rule`，当前仅因 `fla_gdn_prefill_op is not None` 被屏蔽。

在远程单算子微基准直接 A/B（`T=16384, Nk=16, Nv=48, Dk=Dv=128`, BF16）：
- 对比 `DeviceOperator.fla_gdn_prefill` 与 `AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused` 的单层耗时、峰值显存、以及输出 `o` 和 `final_state` 的最大绝对误差与 cos 相似度。
- **决策规则**：若原生 CANN 单层快 `>= 15%`（即 64K 预填充省 `>= 100 ms`）且 `cos >= 0.9999`，增加开关切到原生路径并确认是否同时根治 `fla_npu` 显存碎片问题；否则保持 `fla_npu` 不动，立即止损。

### 6.6 Step 2.5：同构多副本 Prefix-Aware 路由（仅 DP > 1 运维配置）

在不拆分 PD 池的前提下，多副本 `DP=2..8` 若随机轮询，长共享前缀会被分散到多卡导致重复预填充与显存浪费。在网关/路由层开启基于前 4K tokens 哈希的 **Prefix-Aware 路由**（所有卡仍同构执行 Prefill + Decode，严格满足单池约束）。

### 6.7 PR-2 验证矩阵与门禁（Review-Gated）

| 门禁类型 | 测试项 | 通过标准 | 失败处置 |
| :--- | :--- | :--- | :--- |
| **状态正确性红线** | 128K PC90 命中 `118,784` 后生成的首 32 tokens 与冷启动全量预填充（禁用 prefix cache）逐 token 对比，同时比对首步 logits cos | 首步 logits `cos >= 0.9999`，T=0 生成前 32 tokens 完全一致（严防 GDN SSM/conv state 错位静默腐化精度） | 立即回滚 checkpoint 改动，检查 conv_state 4-token 窗口与 ssm_state 对齐偏移 |
| 128K PC90 命中门禁 | 复跑 `03b` profiler 抓包 | `prefix_hit_tokens >= 118,784`（`>= 90.6%`），后缀预填充合并为 **1 个 chunk**，无多余 `4096` chunk | 排查 warmup 末尾 block 写入条件 |
| 性能 ABBA 门禁 | 128K PC90 & 64K PC90 & 64K 非 PC TTFT（NPU6 DP1，ABBA） | 128K PC90 TTFT 下降 **`>= 15%`**（目标 `-0.9 ~ -1.2 s`），64K PC90 TTFT 同步改善或持平，无 OOM | 若 `--mamba-cache-mode all` 显存余量不足，评估最大并发与 block 配额 |

---

## 7. PR-3（P1）：GDN 前端融合四件套（Decode `-1.0 ~ -1.4 ms/step`，3 ~ 4 天）

将 GDN 前端拆成 **4 个独立可测的子单元**，每个子单元独立提供微基准、核级 op_summary 归因与逐字节/高精门禁，严禁打包盲改。

### 7.1 PR-3A：消除 48× `ZerosLike(4, 48, 128)`（预期 `-0.118 ms/step` Decode，`-12 ms` 64K Prefill）

- **源码位置**`[源码确认]`：`vllm_ascend/ops/gdn.py:422-426` 与 `893-896`。
- **问题**：每次 GDN 层前向都执行 `core_attn_out = torch.zeros((num_tokens, 48, 128))`。在无 padding 时（64K Prefill 全 chunk 写入 `9.66 GB` 无效零，Decode M=4 触发 48 次 `ZerosLike`），所有元素紧接着就会被 `_forward_core` 覆写。
- **改动方案**：
  1. `vllm_ascend/ops/gdn.py:422` 改为 `torch.empty((num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim), dtype=hidden_states.dtype, device=hidden_states.device)`。
  2. 在 `_forward_core` 末尾（`893-896` 处写入 `core_attn_out[:num_actual_tokens] = ...` 之后）增加保护：
     ```python
     if num_actual_tokens < core_attn_out.shape[0]:
         core_attn_out[num_actual_tokens:].zero_()
     ```
     （注意 ACL Full Graph 捕获期间若 `num_actual_tokens` 是静态/动态张量或图内分支，需确认在 `FULL_DECODE_ONLY` 下 `num_tokens` 与 `num_actual_tokens` 的关系：当 capture size 恰好命中 `1,2,3,4,5,6` 且 `batch=1` 时，`num_actual_tokens == num_tokens` 静态成立，不发射任何 zero kernel；当存在 padding batch 时，仅清零尾部 padding 行，防止上游 PR #28182 的 NaN 传播问题）。
- **门禁**：
  - 单元测试覆盖 `num_actual_tokens == num_tokens` 与 `num_actual_tokens < num_tokens` 两种情形，用 NaN 污染分配器缓冲（`empty` 后填 `nan`）验证 `out_proj` 输出无 NaN 且与原版逐字节一致。
  - Decode M=4 `op_summary` 中 `ZerosLike(4,48,128)` 计数从 `48` 降为 `0`，净省 `~0.118 ms/step`。

### 7.2 PR-3B：重写 `fused_gdn_gating_kernel` Triton 网格与分块 + 消除 `96× Slice(4, 96)`（预期 `-0.50 ~ -0.60 ms/step` Decode）

- **源码位置**`[源码确认]`：`vllm_ascend/ops/triton/fused_gdn_gating.py:14-99` 与 `vllm_ascend/ops/gdn.py:398-403`。
- **实测根因**：
  1. `fused_gdn_gating_kernel` 在 `M=4, NUM_HEADS=48` 时占 **`0.600 ms/step`（`12.50 us × 48`）**！源码 72-82 行硬编码了 `progs = 56`、`BLK_HEADS = 8`、`BLK_BATCHES = 64`，导致核心 0 循环 6 次处理 4 个有效行，而其余 **55/56 个 Vector Core 全部执行空掩码循环**。
  2. `gdn.py:399-402` 执行 `b, a = ba.chunk(2, dim=-1); b = b.contiguous(); a = a.contiguous()`，额外制造了 **96 次/step `Slice(4, 96)`（`0.175 ms/step`）**。
- **改动方案**：
  1. 修改 `fused_gdn_gating_kernel` 支持传入 `stride_a_m, stride_b_m`（直接读取 `ba` 的非连续视图 `b = ba[:, :48]`, `a = ba[:, 48:]`，或直接传 `ba` 与 `stride_ba_m`！），彻底删除 `gdn.py:401-402` 的 `b.contiguous()` 和 `a.contiguous()`。
  2. 针对 `NUM_HEADS <= 64`（Qwen3.8 为 48）：设置 **`BLK_HEADS = 64`**（`COL_ITER = 1`，单次向量指令覆盖全部 48 heads，消除 6 次内循环！）。
  3. 网格自适应 `batch`：
     - 当 `batch <= 56`（Decode 路径）：`BLK_BATCHES = 1`（或 `4`），`grid = (triton.cdiv(batch, BLK_BATCHES), 1)`，只发射 `1 ~ batch` 个核心，零空转！
     - 当 `batch > 56`（Prefill 路径）：`BLK_BATCHES = 64`，`progs = min(num_cores, triton.cdiv(batch, BLK_BATCHES))`，保持高吞吐。
  4. **同步做一次 10 分钟 A/B**：在 `M=4, H=48` 上对比调优后 Triton 内核 vs 纯 PyTorch 融合表达式（或 CANN 向量算子）的单次与 Graph Replay 耗时，取更快者合入。
- **核心改动参考代码（`fused_gdn_gating.py`）**：

```python
@triton.jit(do_not_specialize=["NUM_HEADS", "NUM_BATCHES", "stride_a_m", "stride_b_m", "beta", "threshold", "ROW_ITER"])
def fused_gdn_gating_fast_kernel(
    g, beta_output, A_log, a, b, dt_bias,
    stride_a_m, stride_b_m,
    NUM_HEADS, NUM_BATCHES, beta, threshold,
    BLK_HEADS: tl.constexpr, BLK_BATCHES: tl.constexpr, ROW_ITER,
):
    i_b = tl.program_id(0)
    head_off = tl.arange(0, BLK_HEADS)
    head_mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=head_mask, other=0.0).to(tl.float32)
    neg_exp_A = -tl.exp(blk_A_log)
    blk_bias = tl.load(dt_bias + head_off, mask=head_mask, other=0.0).to(tl.float32)

    for row_idx in range(0, ROW_ITER):
        batch_off = i_b * ROW_ITER * BLK_BATCHES + row_idx * BLK_BATCHES + tl.arange(0, BLK_BATCHES)
        row_mask = batch_off < NUM_BATCHES
        mask = row_mask[:, None] & head_mask[None, :]
        a_off = batch_off[:, None] * stride_a_m + head_off[None, :]
        b_off = batch_off[:, None] * stride_b_m + head_off[None, :]
        out_off = batch_off[:, None] * NUM_HEADS + head_off[None, :]

        blk_a = tl.load(a + a_off, mask=mask, other=0.0).to(tl.float32)
        blk_b = tl.load(b + b_off, mask=mask, other=0.0).to(tl.float32)
        x = blk_a + blk_bias[None, :]
        softplus_x = tl.where(beta * x <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(beta * x)), x)
        tl.store(g + out_off, (neg_exp_A[None, :] * softplus_x).to(g.dtype.element_ty), mask=mask)
        tl.store(beta_output + out_off, tl.sigmoid(blk_b).to(beta_output.dtype.element_ty), mask=mask)
```

> **亮点**：`blk_A_log`、`-exp(A_log)` 与 `blk_bias` 提到 `row_idx` 循环外只加载与计算一次（原版在每行每列内循环重复 `tl.load` 和 `tl.exp`！），Prefill `T=16384` 下也能显著加速！

- **门禁**：
  - 数值门禁：`M in {1, 4, 6, 32, 4096, 16384}` 下 `g`（FP32）与 `beta_output`（BF16）对比原版最大绝对误差 `<= 1e-5`（`g`）和逐字节/1 ULP 一致（`beta`）。
  - 性能门禁：Decode M=4 `op_summary` 中 `fused_gdn_gating` 从 `12.50 us` 降至 **`<= 4.0 us`**（48 层省 `>= 0.40 ms/step`），且 `Slice(4, 96)` 从 `96` 次降为 `0`（省 `~0.175 ms/step`）。

### 7.3 PR-3C：48 层 GDN 输入 `AddRmsNormDynamicMxQuant` 共享融合（预期 `-0.30 ms/step` Decode，`-55 ms` 64K Prefill）

- **源码位置**`[源码确认]`：`vllm_ascend/compilation/passes/norm_quant_fusion_pass.py:252-390` 与 `vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:126-143`。
- **根因**：48 层 GDN 的 `input_layernorm` 输出同时喂给 `in_proj_qkvz` 和 `in_proj_ba`（`users=2`），导致既有 `AddRMSNormDynamicMXQuantPattern`（要求 `users=1`）完全不命中，每层跑 `1× AddRmsNorm + 2× DynamicMxQuant(4, 5120)`，浪费 `0.30 ms/step`（Decode）与 `~55 ms`（64K Prefill）。
- **改动方案（二选一，推荐方案 1）**：
  - **方案 1（图融合 pass 扩展，零模型改动）**：在 `norm_quant_fusion_pass.py` 新增 `AddRMSNormDualDynamicMXQuantPattern`，匹配「同一 `npu_add_rms_norm` 输出被两个同参数 `npu_dynamic_mx_quant` 消费」的子图，将其替换为**单次** `npu_add_rms_norm_dynamic_mx_quant` 并把同一份 `(qx, scale)` 扇出给下游两个 `npu_quant_matmul`。
  - **方案 2（若实施 PR-3D 合并权重）**：PR-3D 合并 `in_proj_qkvz` 与 `in_proj_ba` 后，`input_layernorm` 输出自动变成 `users=1`，原有 `AddRMSNormDynamicMXQuantPattern` 将自动命中全部 `81 + 48 = 129` 对！**但仍建议先独立合入 PR-3C**，这样即便 PR-3D 因故回退，`-0.30 ms/step` 的确定性收益也已落袋。
- **门禁**：
  - `op_summary` 中 `AddRmsNormDynamicMxQuant` 次数从 `81` 增至 `129`（`+48`），`AddRmsNorm` 减少 `48`，`DynamicMxQuant(4, 5120)` 减少 `96`；输出逐字节与原版一致；净收益 `>= 0.25 ms/step`。

### 7.4 PR-3D（Review-Gated）：`TP=1` 合并 `in_proj_qkvz` + `in_proj_ba`（额外 `-0.26 ms/step` Decode）

- **源码位置**`[源码确认]`：`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`、`vllm_ascend/ops/gdn.py:391-403`、`vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py:79-170`。
- **实测根因**：48 层 `in_proj_ba` 的 `QuantBatchMatmulV3(M=4, K=5120, N=96)` 仅使用 **`Blk=3.0`**（3/28 AIC 核！），消耗 **`0.281 ms/step`（`5.85 us × 48`）**。
- **改动方案（仅 `tp_size == 1` 且开关 `VLLM_ASCEND_MERGE_GDN_QKVZ_BA=1` 启用）**：
  1. **拼接时机（极关键！）**：必须在 `W8A8_MXFP8` 权重加载完成后、**`maybe_trans_nz` 转 NZ 布局之前**（或对 ND 权重/scale 拼接后再统一调用 `maybe_trans_nz_with_scale`）进行拼接！
     - `w_qkvz`: `[16384, 5120]` FP8，`s_qkvz`: `[16384, 160]` uint8 E8M0。
     - `w_ba`: `[96, 5120]` FP8，`s_ba`: `[96, 160]` uint8 E8M0。
     - 沿 `N` 维拼接得到 `[16480, 5120]`（`16480 = 515 × 32`；若 CANN NZ 对齐要求 64 的倍数，则在末尾补 32 行零对齐到 `16512 = 258 × 64`，仅增加 `0.19%` 权重，释放原 `in_proj_ba` 显存）。
  2. 前向仅调用一次 `mixed_qkvzba, _ = self.in_proj_qkvzba(hidden_states)`，切片取 `mixed_qkv = mixed_qkvzba[:, :10240]`、`z = mixed_qkvzba[:, 10240:16384]`、`b = mixed_qkvzba[:, 16384:16432]`、`a = mixed_qkvzba[:, 16432:16480]`（`b`、`a` 直接非连续视图喂给 PR-3B 的 `fused_gdn_gating_fast_kernel`！）。
- **门禁（Review-Gated）**：
  - 数值门禁：64K 随机 + 真实激活输入下，合并 QMM 切出的 `qkv`、`z`、`b`、`a` 与原分立双 QMM 对比，FP8 矩阵乘满足 `max_abs_diff == 0` 或 `cos >= 0.999999`（仅当 K 维累加顺序一致时逐字节一致）。
  - 性能门禁：`in_proj_qkvzba` 相比原 `in_proj_qkvz + in_proj_ba` 单层净快 `>= 4.5 us`（48 层净省 `>= 0.22 ms/step`）；且 `AddRmsNormDynamicMxQuant` 自动命中。
  - 回滚规则：环境变量 `VLLM_ASCEND_MERGE_GDN_QKVZ_BA=0` 一键回退到 PR-3C。

---

## 8. PR-4（P1）：Decode `1.82 ms` Host Gap 拆解 + 剩余 GDN `Slice` 清理（3 ~ 4 天）

### 8.1 Step 4.1：定位并压降 `1.82 ms/step (8.8%)` Decode Host Gap 与 AICPU 算子

当前 `02b_decode_64k_m4_top35.txt` 显示 `Wall 20.73 ms - Kernel 18.91 ms = 1.82 ms/step (8.8%)`，同时存在 AICPU `QuantFlashAttnMetadata` (`0.154 ms`) + `Cummax` (`0.099 ms`) = `0.253 ms`。

1. **首要核查 `VLLM_USE_FASTOKENS`**：12-17 诊断日志显示脚本被迫设置了 `VLLM_USE_FASTOKENS=0`（容器未安装 `fastokens`）。核实官方镜像仓库是否存在 `fastokens` wheel；若可安装，在对称基线上单变量 A/B 测试 `VLLM_USE_FASTOKENS=1` vs `0` 对 `1.82 ms` Gap 的收益。
2. **Host Timeline 精细拆账**：在 DP1 64K Decode 稳态抓取 20 steps 的 Python cProfile + `torch_npu.profiler`（开启 `record_shapes=False, with_stack=True, activities=[CPU, NPU]`），把 `1.82 ms` 精确拆解到：
   - Graph replay 启动前后的 Python 调度 / `input_batch` 拷贝 / `MambaSpecDecodeGPUContext` 同步；
   - Speculative verify / rejection sampler 阶段是否触发了隐式 **Device-to-Host (`DtoH`) 同步点**（重点检查 `Cummax` `0.099 ms` 与 `.item()`/`.cpu()` 调用！）；
   - `QuantFlashAttnMetadata`（`0.154 ms` AICPU）：检查每 step 被调用次数（Target 1 次 + Draft 3 次？），排查能否与 ACL graph update 合并或在 `K=5` 下避免按步重复构造。
3. **目标**：回收 Host Gap + AICPU 开销 **`>= 0.60 ms/step`**（压低至 `< 1.1 ms/step`）。

### 8.2 Step 4.2：清理剩余 240 次/step GDN `Slice`（`0.751 ms/step`）

PR-3B 消除 `96× Slice(4, 96)` 后，Decode Top-35 中仍余 3 项 `Slice`：
- `Slice(4, 10240)`：144 次/step，**`0.376 ms/step`**（48 层 × 3 次，`mixed_qkv` 拆分 `q(2048) / k(2048) / v(6144)`）；
- `Slice(4, 16384)`：48 次/step，**`0.196 ms/step`**（48 层 × 1 次，`mixed_qkvz` 拆分 `mixed_qkv(10240) / z(6144)`）；
- `Slice(4, 128, 128)`：48 次/step，**`0.179 ms/step`**（核实具体产生点，疑似 GDN `ssm_state` 或 `conv_state` / `core_attn_out` 切片）。

**执行步骤**：
1. 用 `torch.profiler`（`with_stack=True`）10 分钟内确认上述 3 组 `Slice` 的精确 Python 行号。
2. **融合切分核 / 零拷贝重构**：
   - 将 `mixed_qkvz`（或 PR-3D 的 `mixed_qkvzba`）的切分与 `causal_conv1d_update` 后对 `mixed_qkv` 的 `q/k/v` 切分，改为单个轻量 Triton `split_copy`（或直接融合进 `l2norm_fwd`：当前 `l2norm_fwd_kernel2` 跑 96 次 `0.191 ms`，若让单个 Triton 核同时读非连续 `q`、`k` 做 L2 norm 并输出连续 `q_norm, k_norm`，同时一次拷出 `v`，可把 **144× `Slice(4,10240)` (`0.376 ms`) + 96× `l2norm_fwd` (`0.191 ms`) = `0.567 ms`** 压缩到 **48 次单核 `~0.16 ms`**，净省 **`~0.40 ms/step`**！）。
   - 对 `Slice(4, 16384)`：检查 `causal_conv1d_update` 是否支持传入 `mixed_qkvz[:, :10240]` 的 strided tensor（避免先做一次 contiguous slice），若不支持则在 `in_proj` 后单次融合拷贝。
- **门禁**：
  - 融合 `split_qkv + l2norm_qk` 核与原版输出逐元素误差 `<= 1e-4`（BF16）；
  - Decode M=4 `op_summary` 中总 `Slice` 耗时从 `0.926 ms/step` 压降至 **`<= 0.30 ms/step`**（含 PR-3B 合计净省 `>= 0.60 ms/step`）。

---

## 9. Phase 5：全量组合 ABBA 验收与交付签收（1.5 天）

### 9.1 统一实验纪律（遵循 Benchmark Checklist）

1. **固定卡对**：DP1 固定 `NPU6`，DP2 固定 `NPU6+7`（同为 Ascend950DT 96 GiB），所有会话前执行 `cleanup_npu.sh`。
2. **ABBA 交错**：每个负载按 `Baseline(B0) -> Optimized(O1) -> Optimized(O2) -> Baseline(B2)` 跑满 4 个 valid sessions，任何 session 启动失败、命中率偏离 `> 2%` 或提前退出必须判定无效并自动清场重跑，严禁用单 session 报结果。
3. **预热与指标口径**：PC90 负载必须先执行完整 prefix warmup 并验证 `prefix_cache_hit_rate` 打印值；报告同时给出 `TPOT`、`ITL`、`TTFT (mean / p99)`、`Output tok/s`、`E2EL p99`、`MTP accept_rate / accept_len`。

### 9.2 最终验收矩阵与签收门禁

| 序号 | 负载矩阵 | 并发与拓扑 | 基线 `B0` 参考（`K=3`）`[已实测]` | 最终签收门禁（`O / B0`） |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **64K PC90**（核心 KPI） | `batch=1`, DP1 (`NPU6`), 100p | TPOT `5.0 ms`, TTFT `1.31 s` | **TPOT `<= 3.5 ms` (`-30%+`)**, TTFT `<= 1.00` |
| 2 | **64K PC90 DP2**（核心 KPI） | `batch=2`, DP2 (`NPU6+7`), 100p | TPOT `5.2 ms`, Output `~310 tok/s` | **TPOT `<= 3.7 ms` (`-28%+`)**, Output `>= 1.25×` |
| 3 | **128K PC90**（核心 KPI） | `batch=1`, DP1 (`NPU6`), 50p | TPOT `5.3 ms`, TTFT `3.27 ~ 4.30 s` | **TPOT `<= 3.7 ms` (`-30%+`)**, **TTFT 降 `>= 18%`** |
| 4 | **128K PC90 DP2**（核心 KPI） | `batch=2`, DP2 (`NPU6+7`), 50p | 待 Phase 0 录基线 | **TPOT 降 `>= 25%`**, **TTFT 降 `>= 18%`** |
| 5 | **64K 非 PC 全量预填充** | `batch=1`, DP1 (`NPU6`), 20p | TTFT `9.14 s` | **TTFT `<= 8.70 s` (`-5%+`)**, 无 OOM |
| 6 | **16K/1K 非 PC 稳态** | `batch=8`, DP2 (`NPU6+7`), 100p | 待 Phase 0 录基线 | **TPOT `<= 0.90`**, **Output `>= 1.08×`**, TTFT `<= 1.00` |
| 7 | **真实多样语料 100 条** | `batch=1`, DP1 (`NPU6`), out=256 | 待 Phase 0 录基线 | **TPOT `<= 0.85`**（验证 FR-Spec 在低接受率下仍正收益） |
| 8 | **精度与正确性签收** | GSM8K 200 题 5-shot (T=0) + 128K 缓存一致性 | GSM8K `~0.960` | GSM8K 差值 `<= 0.5 pp`；128K 缓存首步 logits `cos >= 0.9999` |

### 9.3 生产开关与一键回滚总表

所有改动均通过环境变量独立控制，任意特性出现线上异常可在 1 分钟内关闭而不影响其余组件：

| 组件 | 环境变量开关 | 推荐生产默认值 | 回滚值 |
| :--- | :--- | :--- | :--- |
| 既有 Scheme A PR-1（`SwigluMxQuant`） | `VLLM_ASCEND_SCHEME_A_MID=1` | `1`（阈值 `4096`） | `0` |
| PR-1 Draft BF16 FR-Spec | `VLLM_MTP_FRSPEC_VOCAB_PATH` | `/path/to/frspec_vocab_32768.pt`（或 `65536`） | `""`（空字符串） |
| PR-1 MTP 深度 | `--speculative-config '{"num_speculative_tokens":5}'` | `5`（视真实语料可设 `4`） | `3` |
| PR-2 GDN Prefix Checkpoint 修复 | `--mamba-cache-mode all` / `VLLM_ASCEND_GDN_CKPT_FIX=1` | 开启 | 关闭 / `align` |
| PR-3A/3B/3C GDN 前端三项 | `VLLM_ASCEND_GDN_FAST_FRONT=1` | `1` | `0` |
| PR-3D `in_proj_qkvz+ba` 合并（TP=1） | `VLLM_ASCEND_MERGE_GDN_QKVZ_BA=1` | `1`（仅 `TP=1` 生效） | `0` |
| PR-4 `fastokens` 与融合 `split_l2norm` | `VLLM_USE_FASTOKENS=1` / `VLLM_ASCEND_GDN_FUSED_SPLIT_L2=1` | `1`（若环境已装 `fastokens`） | `0` |

### 9.4 最终交付产物清单

远程验证完成后，统一归档至 `/home/s00910136/megaffn_opti/tp1_opti/reports/`：
1. `RESULT_TP1_NO_QUANT_FINAL.md`（全量 ABBA 表格、逐 PR 消融归因、与基线 `B0` 对比）
2. `op_summary_before_after_64k_decode.txt` 与 `op_summary_before_after_128k_pc90_prefill.txt`（算子级核计数与耗时逐行核销）
3. `gsm8k_200_comparison.json` 与 `real_diverse_100_mtp_report.csv`（精度与真实接受率证明）
4. 各 PR 独立 patch 文件与一键回滚验证日志
