# 软件规格书：Qwen3.8-27B TP=1 无量化改动端到端性能优化

> 版本：v1.0（2026-12-17）
> 依据：`TASK_TP1_NO_QUANT_OPTI_20261217.md`
> 目标模型：`Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，W8A8 MXFP8，
> 64 层 = 48 GDN + 16 Full Attention，1 层 MTP，H=5120，I=17408，V=248320，
> `lm_head` 保持 BF16）
> 运行时：Ascend950DT 96 GiB 对称卡（本次实现/验证使用 NPU6，DP2 用 NPU6+7），
> CANN 9.2.1，Python 3.12.16，vLLM 0.30.0 (`ced6857`)，
> vllm-ascend `0.30.1.dev61+gf793d4821`，fla_npu 26.9.1

---

## 1. 范围与硬约束

### 1.1 硬约束（不可违反）
1. `TP=1`，不引入任何跨卡张量切分。
2. 零低精度量化改动：不引入 MXFP4/INT4/KV 量化改动；Target `lm_head`
   (`[248320, 5120]` BF16) 与 Draft 侧源权重均保持 BF16；Draft FR-Spec 只做
   **无损词表子集切片**，不改变 Target 全词表验证语义。
3. 单池同构部署，不做异构 PD 分离。
4. 验收指标：低并发 PC90 TPOT（64K/128K）与长上下文 TTFT；输出分布与基线严格
   一致（T=0 贪心逐 token 一致）。

### 1.2 本规格书交付范围（实现优先级）
| 模块 | 优先级 | 本版实现 | 开关（默认关闭=official 基线） |
| :--- | :---: | :--- | :--- |
| PR-1 Draft BF16 FR-Spec + MTP K 配置 | P0 | **已实现并验证**：`Qwen3_5MTP` 短表 logits/采样映射（ModelWithContext 捕获兼容）+ 词表构建/覆盖率校验 + K 由启动参数配置 | `VLLM_MTP_FRSPEC_VOCAB_PATH`（空=关闭）；K 由 `--speculative-config` |
| PR-3A 消除 GDN `ZerosLike` | P1 | **已实现并验证**：`torch.empty` + padding 尾部清零 | `VLLM_ASCEND_GDN_FAST_FRONT=1` |
| PR-3B GDN gating Triton 重写 + 去 `Slice(4,96)` | P1 | **已实现并验证**：新 strided kernel + 删除 `b/a.contiguous()`（数值逐位一致） | `VLLM_ASCEND_GDN_FAST_FRONT=1` |
| PR-3C GDN Norm+Quant 共享融合 | P1 | 规格设计（后续 PR，见 §3.4） | 计划 `VLLM_ASCEND_GDN_FAST_FRONT` 子开关 |
| PR-3D `in_proj_qkvz+ba` 合并 | P1 | 规格设计（后续 PR，见 §3.5，Review-Gated） | 计划 `VLLM_ASCEND_MERGE_GDN_QKVZ_BA` |
| PR-2 128K PC90 2-Block 缓存回退 + Prefill Gap | P0 | 规格设计 + 现状诊断脚本（见 §4）；本轮未改核心逻辑（需 Review-Gated 状态正确性） | 计划 `VLLM_ASCEND_GDN_CKPT_FIX` / `--mamba-cache-mode` |
| PR-4 Host Gap + 剩余 Slice | P1 | 现状检查 + fastokens 可用性验证；Slice 融合为后续 PR（见 §5） | `VLLM_USE_FASTOKENS` |

说明：所有已实现改动均以环境变量显式开关隔离；未设置开关时行为与官方基线
逐行等价（official arm）。Opti arm 打开已实现开关并在同一二进制/同一卡上对比。

---

## 2. 系统架构与数据流

### 2.1 运行时组件
```
API Server (OpenAI) 
  └─ EngineCore / NPUWorker (TP=1, DP=1/2)
       ├─ Target Qwen3_5ForConditionalGeneration (64 layers, BF16 lm_head)
       └─ Draft Qwen3_5MTP (1 layer)
            ├─ Qwen3_5MTP.compute_logits / get_top_tokens   ← PR-1 修改点
            └─ AscendMTPSpeculator.sample_draft            ← PR-1 修改点
       └─ GDN attention (48 layers, vllm_ascend/ops/gdn.py)
            ├─ forward(): core_attn_out 分配              ← PR-3A 修改点
            └─ _forward_core(): fused_gdn_gating          ← PR-3B 修改点
```

### 2.2 PR-1：Draft 侧无损 BF16 FR-Spec

#### 2.2.1 离线词表产物接口
- 文件：`frspec_vocab_<V>.pt`（`torch.save`），字段：
  - `shortlist_ids`: `torch.int64[V]`，排序后的全局 token id 子集，值域
    `[0, vocab_size)`，无重复，包含 `all_special_ids` 与 `range(min(256,V))`；
  - `vocab_size`: `int`（248320）；
  - `coverage`: `float`（训练/校验语料 token 覆盖率，记录用）；
  - `corpus_tokens`: `int`。
- 默认 `V=32768`（336 MB BF16），同时支持 `V=65536`（671 MB）。构建脚本：
  `tp1_opti/pr1_frspec/build_frspec_vocab.py`，语料支持文本/jsonl/目录递归。
- 覆盖率硬门槛（留出验证集，见 `validate_frspec_vocab.py`）：
  - `V=32768`: coverage >= 96.5%
  - `V=65536`: coverage >= 98.5%
- 验证集：`tp1_opti/pr1_frspec/corpus/real_diverse_100.jsonl`，100 条
  （中文问答 30 + 代码生成 30 + 英文推理/GSM8K 40，`max_tokens=256`），
  与统计语料严格分离（GSM8K 题目按题号集合切分）。

#### 2.2.2 模型侧接口（`vllm/model_executor/models/qwen3_5_mtp.py`）
在 `Qwen3_5MTP` 中新增/修改：
1. `__init__`：
   - 读取 `VLLM_MTP_FRSPEC_VOCAB_PATH`；未设置/空 → FR-Spec 关闭，行为与官方一致。
   - 校验 `vllm_config.speculative_config.draft_sample_method == "greedy"`；
     若为 `"probabilistic"` 或 `enable_adaptive_verification=True` 则抛
     `NotImplementedError`（短表 logits 与全词表 draft_logits 缓存/置信度缓冲不兼容）。
   - 初始化属性：`self.frspec_short_vocab = False`、
     `self.register_buffer("frspec_weight", None, persistent=False)`、
     `self.register_buffer("draft_id_to_target_id", None, persistent=False)`。
2. `_maybe_init_frspec()`：在 `load_weights` 末尾调用（必须在 ACL Graph 捕获前）：
   - 读取短表 `shortlist_ids`（int64, 长度 V_short，按升序）；
   - 从已加载的 `self.lm_head.weight` 上切片 BF16 连续权重：
     `W_short = lm_head.weight.data[shortlist_ids.to(device)].contiguous()`
     （`lm_head.weight` 本身**不修改、不释放**）；
   - 注册 `frspec_weight = W_short`（BF16，`[V_short, 5120]`）；
   - 注册偏移映射表 `draft_id_to_target_id = shortlist_ids - arange(V_short)`
     （int64），使 `global_id = local_id + d2t[local_id]`，兼容
     `LocalArgmaxMixin` 的偏移约定；
   - 打印一行启动日志：`[FR-SPEC] loaded ... V_short=... path=...`；
   - 设置 `self.frspec_short_vocab = True`；
   - 断言 `lm_head.weight.data_ptr()` 前后不变、shape/dtype 未变（零污染）。
3. `compute_logits(hidden_states, spec_step_idx=0)`：
   - FR-Spec 开：`return F.linear(hidden_states, self.frspec_weight)` → `[M, V_short]`
     BF16；**禁止** scatter 回 `[M, V_full]`；
   - FR-Spec 关：保持 `self.logits_processor(self.lm_head, hidden_states)`。
4. `get_top_tokens(hidden_states)`（`LocalArgmaxMixin` 路径，当
   `use_local_argmax_reduction=True` 时生效）：
   - FR-Spec 开：短表 logits argmax 后返回 `top + d2t[top]`（全局 token id）；
   - FR-Spec 关：调用 `super().get_top_tokens(...)`。

#### 2.2.3 Speculator 映射接口（`vllm_ascend/worker/v2/spec_decode/mtp/speculator.py`）
- 重写 `AscendMTPSpeculator.sample_draft(...)`：
  - 调用 `super().sample_draft(...)` 得到 draft token ids；
  - 若 `getattr(self.model, "frspec_short_vocab", False)` 为真且
    `not self.use_local_argmax_reduction`，把局部 id 映射为全局 id：
    `d2t = self.model.draft_id_to_target_id; out = out + d2t[out]`；
  - `use_local_argmax_reduction=True` 时 `get_top_tokens` 已完成映射，不重复映射；
  - 该映射在 FULL graph 捕获阶段同样执行，单次 Gather/index 操作，无 D2H 同步。
- 输出 Contract：`draft_tokens` 与官方相同，均为全局 `[0, vocab_size)` token id，
  后续 Target 验证/拒绝采样完全复用官方逻辑；若目标 token 不在短表，Draft 候选被
  Target 拒绝并由 Target 真实分布输出，T=0 下最终输出逐 token 与基线一致。

### 2.3 PR-3A/3B：GDN Fast Front（`vllm_ascend/ops/gdn.py`、`ops/triton/fused_gdn_gating.py`）

统一开关：`VLLM_ASCEND_GDN_FAST_FRONT=1`（未设置/0 走官方路径）。

#### 2.3.1 PR-3A：消除 48× `ZerosLike(4,48,128)`
- `gdn.py` `forward()`：
  - 开：`core_attn_out = torch.empty((num_tokens, num_v_heads//tp, head_v_dim), dtype, device)`；
  - 关：保持 `torch.zeros(...)`。
- `_forward_core()` 写完 `core_attn_out[:num_actual_tokens]` 之后：
  `if fast_enabled and num_actual_tokens < core_attn_out.shape[0]:
       core_attn_out[num_actual_tokens:].zero_()`
- 保证：padding 尾部行始终为 0（保持原 `zeros` 语义，防 NaN 传播）；
  当 `num_actual_tokens == num_tokens`（batch=1、capture size 命中 1..6）时不额外发射 kernel。

#### 2.3.2 PR-3B：`fused_gdn_gating` 重写 + 去 `Slice(4,96)`
- `gdn.py` `forward()`：开 fast front 时删除
  `b = b.contiguous(); a = a.contiguous()`，直接把 `_split_ba_for_tp(ba)` 的
  非连续视图 `b/a` 传入 `_forward_core`；关闭时保留原 `.contiguous()`。
- `fused_gdn_gating.py` 新增 kernel `fused_gdn_gating_fast_kernel`：
  - 入参显式 `stride_a_m, stride_b_m`（支持 `ba[:, :48]` / `ba[:, 48:]` 视图）；
  - `BLK_HEADS = triton.next_power_of_2(num_heads)`（Qwen3.8 num_heads=48 → 64，
    单次列块覆盖全部 heads，消除原 6 次列循环）；
  - `A_log`、`dt_bias` 及其 `-exp(A_log)`/`blk_bias` 在 kernel 内只加载/计算 1 次
    （原版在每行每列内循环重复加载与 `exp`）；
  - 自适应 batch 网格：
    - `batch <= 64`（Decode）：`BLK_BATCHES = next_power_of_2(batch)`，`grid=(1,1)`，
      单 program 覆盖全部有效行/heads，无 55/56 核空转；
    - `batch > 64`（Prefill）：`BLK_BATCHES=64`，`grid=(cdiv(batch,64),1)`；
  - 数学公式逐项保持：`softplus = where(beta*x<=threshold, (1/beta)*log(1+exp(beta*x)), x)`，
    `g = -exp(A_log)*softplus` (FP32)，`beta_output = sigmoid(b)` (BF16 输出)；
  - 仅当开关打开且 `num_heads <= 64` 时走 fast kernel；否则回退原 kernel。
- 输出形状/dtype contract 保持与官方 `fused_gdn_gating_patch` 一致：
  `g: [1, batch, num_heads] fp32`, `beta_output: [1, batch, num_heads] bf16`。

### 2.4 未实现 PR 的规格设计（后续迭代）
#### 2.4.1 PR-3C：48 层 GDN 输入 `AddRMSNormDynamicMXQuant` 共享融合
- 位置：`vllm_ascend/compilation/passes/norm_quant_fusion_pass.py`。
- 现状：已注册 `AddRMSNormDynamicMXQuantPattern`（`users=1`）；48 层 GDN
  `input_layernorm` 输出被 `in_proj_qkvz` 与 `in_proj_ba` 两个 projection 消费
  （2 个 `npu_dynamic_mx_quant`），不匹配；Decode op_summary 中 81 次
  `AddRmsNormDynamicMxQuant` + 49 次 `AddRmsNorm` + 96 次 `DynamicMxQuant(4,5120)` 印证。
- 设计：新增 `AddRMSNormDualDynamicMXQuantPattern`，匹配
  `out = npu_add_rms_norm(x,res,w,eps); (q0,s0)=npu_dynamic_mx_quant(out[0]); (q1,s1)=npu_dynamic_mx_quant(out[0])`
  替换为单次 `npu_add_rms_norm_dynamic_mx_quant`，将同一 `(q,s)` 扇出给两个下游
  `npu_quant_matmul`；门禁：`AddRmsNormDynamicMxQuant` 81→129、`AddRmsNorm` 49→1、
  `DynamicMxQuant(4,5120)` 96→0，逐字节一致，收益 >=0.25 ms/step。若 PR-3D
  合并权重落地，`users` 自动变 1，原 pattern 可直接命中。

#### 2.4.2 PR-3D：TP=1 合并 `in_proj_qkvz + in_proj_ba`（Review-Gated）
- 在 `W8A8_MXFP8` 权重加载完成后、`maybe_trans_nz` 转 NZ 前按 N 维拼接：
  `w_qkvz [16384,5120] FP8 + w_ba [96,5120] FP8 → [16480/16512,5120]`，
  scale 同理 `[160] + [1]`；前向单次 QMM 后切片 `mixed_qkv/z/b/a`（b/a 非连续
  视图直接喂 PR-3B kernel）。开关 `VLLM_ASCEND_MERGE_GDN_QKVZ_BA=1`（仅 TP=1）。
  门禁：max_abs_diff==0 或 cos>=0.999999；单层净快 >=4.5 us；一键回退。

#### 2.4.3 PR-2：128K PC90 2-Block 缓存回退与 Prefill Gap
- 实测：共享前缀 118784 tokens（58×2048），warmup 120832（59×2048），
  实际命中 114688（56×2048，87.5%），trace 出现 4096+12288 两段 chunk。
- 当前代码现状（本容器）：vLLM 核心已具备
  `get_mamba_prefill_checkpoint_position` / `is_mamba_prefill_checkpoint_valid` /
  `MambaSpec.prefill_checkpoint_alignment/num_prefill_checkpoint_blocks` 与
  `mamba_cache_mode="align"` 自动启用；vllm-ascend 侧尚未实现 Qwen3.5 GDN 的
  `prefill_checkpoint_alignment` 与 chunk 内中间 checkpoint 导出（无
  `ops/gdn_checkpoint.py`），且 `--mamba-cache-mode all` 在 `Qwen3_5MTP`/`Qwen3_5`
  中显式 `NotImplementedError`。
- 设计：按任务书 §6 分支 B，实现 GDN state checkpoint 机制：
  在 `vllm_ascend` 为 GDN backend 设置 `prefill_checkpoint_alignment=64` 与
  `num_prefill_checkpoint_blocks`，在 chunked prefill 内部按对齐边界导出 conv/ssm
  state 并落盘到 checkpoint block；并加入交叉验证（PC90 首 32 token 与冷启动逐
  token 一致，logits cos>=0.9999）。需人工 Review 后合入。

#### 2.4.4 PR-4：Decode Host Gap / 剩余 Slice
- `VLLM_USE_FASTOKENS=1` 可用性：本环境已安装 `fastokens 0.2.0`，满足
  vLLM `_MIN_FASTOKENS_VERSION=0.2.0`；本轮在 official/opti A/B 中保持两臂一致
  （默认 0），在报告中单列建议。
- 剩余 `Slice(4,10240)` 144/step + `Slice(4,16384)` 48/step 设计为融合
  `split_qkv + l2norm_qk` Triton kernel；列为后续 PR，不在本轮合入主对比。

---

## 3. 配置与接口契约

### 3.1 环境变量开关
| 变量 | 取值 | 行为 |
| :--- | :--- | :--- |
| `VLLM_MTP_FRSPEC_VOCAB_PATH` | 空 / 路径 | 空=官方全词表 Draft；路径=加载短表（BF16切片） |
| `VLLM_ASCEND_GDN_FAST_FRONT` | 0/1 | 1=PR-3A+3B 全部；0/未设置=官方 GDN 路径 |
| `VLLM_USE_FASTOKENS` | 0/1 | 本轮两臂均 0，保持变量一致 |

### 3.2 服务启动参数（两臂共同基线）
- `--data-parallel-size {1|2} --tensor-parallel-size 1`
- `--kv-cache-dtype mxfp8 --enable-prefix-caching`
- `--max-model-len 153600 --max-num-batched-tokens 16384 --max-num-seqs 32`
- `--gpu-memory-utilization 0.90`
- `--trust-remote-code --dtype bfloat16 --quantization ascend`
- `--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":<K>}'`
  - Official arm: `K=3`；Opti arm: `K=5`
- `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32,48,64,128]}'`
- `--async-scheduling --additional-config '{"enable_cpu_binding":true,"weight_nz_mode":2}'`
- `--served-model-name qwen3.8 --host 0.0.0.0 --port 9098`

### 3.3 日志与可观测性
- FR-Spec 启动打印 `[FR-SPEC] ... V_short=... coverage=...`；关闭时无日志且无额外显存。
- GDN fast front 打印 `[GDN-FAST-FRONT] enabled`（仅开关打开时）。
- AISBench 结果收集沿用 `ais_bench_prefix_cache` analysis（命中率、accept_rate、
  accept_len）与 AISBench perf CSV（E2EL/TTFT/TPOT/ITL/OutputTokenThroughput）。

### 3.4 错误处理与回滚
- 词表文件缺失/形状不符/存在重复或越界 id → 启动即抛 `ValueError`，不静默回退。
- FR-Spec 与 probabilistic sampling / adaptive verification 不兼容 → 启动即报错。
- GDN fast front 数值单元测试失败 → 开关置 0 回退；开关关闭时零额外分支成本（仅
  Python 层 if，不改变算子图）。
- 全部改动保存为独立 patch 于 `tp1_opti/patches/`，支持 `git apply -R` 一键回滚。

---

## 4. 验证与性能对比方案

### 4.1 单元与正确性验证
1. `validate_frspec_vocab.py`：检查 `shortlist_ids` 唯一/有序/包含 special 与
   前 256 token；计算验证集 prompt/reference token 覆盖率并执行门槛断言。
2. `test_gdn_fast_front.py`：在 NPU6 上对 `fused_gdn_gating` 官方 kernel vs
   fast kernel 做数值对比（`M∈{1,4,6,32,4096,16384}`、`NUM_HEADS=48`、bf16/fp32、
   含非连续 `stride=96` 视图），断言 `g` 最大绝对误差 <=1e-5、`beta_output`
   一致（<=1 ULP），并微基准两种 kernel 耗时。
3. T=0 贪心输出一致性测试：固定 prompt，对比 official vs opti 生成 token 序列。
4. 服务 smoke：确认启动日志含 FR-Spec 加载信息；AISBench 请求 0 failed；
   实际 prefix cache hit ~90%。

### 4.2 AISBench 性能对比（official vs opti）
使用已 prepare 的 PC90 场景（block_size=2048，target_hit_rate=0.9，warmup 模式）：
| Case | Scenario | 负载 | 拓扑 |
| :--- | :--- | :--- | :--- |
| 64K PC90 | `diag_tp1_20261216/configs/scenario_b1_64k_30.json` | 30p 64K/1K batch=1 | DP1 NPU6 |
| 128K PC90 | `diag_tp1_20261216/configs/scenario_b1_128k_30.json` | 30p 128K/1K batch=1 | DP1 NPU6 |

- Official arm：`K=3`，`VLLM_MTP_FRSPEC_VOCAB_PATH=""`，`VLLM_ASCEND_GDN_FAST_FRONT=0`。
- Opti arm：`K=5`，`VLLM_MTP_FRSPEC_VOCAB_PATH=<frspec_vocab_32768.pt>`，
  `VLLM_ASCEND_GDN_FAST_FRONT=1`。
- 每个 arm 每 case 独立起服（`CLEAR_CACHE=1` 首次）并跑完整 AISBench
  `ais_bench_prefix_cache.cli run`；采集 analysis.json/ais.json/ais.csv 到
  `tp1_opti/reports/`；记录 TPOT/ITL/TTFT/Output/accept_rate/accept_len/hit_rate/failed。
- 对比输出：`tp1_opti/reports/RESULT_OFFICIAL_VS_OPTI_20261217.md`（表格 + 归因）。

### 4.3 验收判据（本轮）
- 词表覆盖率：`V=32768 >= 96.5%`（验证集）；否则切 `V=65536`。
- GDN kernel 数值：`g` max_abs_diff <=1e-5；`beta_output` 一致。
- E2E：所有 session `failed_requests=0`，`hit_rate` 与 official 差异 <=2pp；
  T=0 输出逐 token 一致。
- 性能：opti 相对 official 在 64K/128K PC90 的 TPOT 下降（目标 >=25%），
  TTFT 不退化（<=+2%），Output tok/s 提升；否则记录原因并回退相应开关。


---

## 8. 2026-12-17 实施与验证结果

- 实现文件：
  - `/vllm-workspace/vllm/vllm/model_executor/models/qwen3_5_mtp.py`
    （FR-Spec 短表权重切片、`compute_logits`、`get_top_tokens`、
    启动自检；修复点：ACL Graph 捕获时 speculator.model 被
    `ModelWithContext` 包装，必须在 `AscendMTPSpeculator.sample_draft`
    中通过 `original_model` 读取 `frspec_short_vocab` /
    `draft_id_to_target_id`，否则映射会漏出捕获图导致接受率跌至 ~8%）
  - `/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp/speculator.py`
  - `/vllm-workspace/vllm-ascend/vllm_ascend/ops/gdn.py`
  - `/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py`
- 词表覆盖率（留出 100 题）：V=32768 总覆盖 99.13%（prompt 99.44%，ref 96.48%，
  总覆盖 >=96.5% PASS）；V=65536 总覆盖 99.65%（PASS）。
- GDN fast kernel 数值：M∈{1,4,6,32,4096,16384} 全部 `max|Δg|=0`、beta 逐位一致。
- AISBench（NPU6 DP1 batch1 30p，64K/128K PC90）：
  - 64K TPOT 5.00→3.40 ms（-32.0%），ITL 19.70→18.20 ms，Output +35.2%；
  - 128K TPOT 5.30→3.70 ms（-30.2%），ITL 21.10→20.00 ms，Output +23.9%；
  - hit_rate 两臂一致（0.8906/0.8984），failed=0；T=0 5 条 prompt 输出逐字一致。
  - opti accept_rate 89.2%/89.9%（V=32768 短表对 PC90 top-1 覆盖约 90%），
    accept_len 3.97/3.98→5.46/5.50。
  - 详情与未完成项（PR-2 TTFT、PR-3C/3D、PR-4）见
    `reports/RESULT_OFFICIAL_VS_OPTI_20261217.md`。
