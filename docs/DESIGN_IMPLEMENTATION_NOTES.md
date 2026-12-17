# 实现设计与关键问题记录

## 1. PR-1：Draft BF16 FR-Spec

### 数据结构
- 短表文件（`torch.save`）：`shortlist_ids` int64[V_short]，升序去重，
  包含所有 special token 与前 256 个基础 token；`vocab_size=248320`。
- `Qwen3_5MTP`（`vllm/model_executor/models/qwen3_5_mtp.py`）在
  `load_weights` 末尾调用 `_maybe_init_frspec()`：
  - 从已加载的 `self.lm_head.weight` 按 `shortlist_ids` 做
    `index_select(0)` 复制出 `frspec_weight`（BF16 `[V_short, 5120]`，
    V=32768 约 320 MiB），原 `lm_head.weight` 保持不变；
  - 注册偏移表 `draft_id_to_target_id[k] = shortlist_ids[k] - k`，
    使 `global = local + d2t[local]`，同时兼容 `LocalArgmaxMixin.get_top_tokens`；
  - 启动时做 self-check：`full_logits[:, shortlist_ids]` 与
    `F.linear(hidden, frspec_weight)` 逐元素一致（`max_abs_diff=0`）。
- `compute_logits`：FR-Spec 开启时返回 `F.linear(hidden_states, frspec_weight)`
  （`[M, V_short]`），不做 `[M, 248320]` scatter；
- `get_top_tokens`：短表 argmax 后 `top + d2t[top]` 映射为全局 id；
- 约束：`draft_sample_method` 必须为 `greedy`，且不允许
  `enable_adaptive_verification=True`（否则启动即报 `NotImplementedError`）。

### 关键问题：ACL Graph 捕获时映射丢失
- 现象：初版 K=5 + FR-Spec 测试中，Target 贪心输出仍与基线逐字一致，
  但 Draft 接受率骤降到 ~8%，TPOT 反而升到 12.9 ms。
- 原因：`vllm_ascend/worker/v2/spec_decode/autoregressive/aclgraph.py` 的
  `model_capture_wrapper` 在捕获期间把 `speculator.model` 替换为
  `ModelWithContext(original_model)`；该包装器只委托了
  `compute_logits`/`get_draft_logits` 等方法，不转发自定义属性
  `frspec_short_vocab` / `draft_id_to_target_id`。因此
  `AscendMTPSpeculator.sample_draft` 中
  `getattr(self.model, "frspec_short_vocab", False)` 在捕获时为 False，
  图里只记录了局部 id 采样，重放时输出局部 id（0..32767）导致 Target 大量拒绝。
- 修复：在 `speculator.py` 中通过
  `orig_model = getattr(self.model, "original_model", self.model)` 读取上述属性，
  保证捕获时也把 `draft_tokens + d2t[draft_tokens]` 映射算子录入 ACL Graph。
  修复后 PC90 测试 K=5 平均接受长度恢复到 ~5.5（K=3 下限 ~3.98）。

## 2. PR-3A/3B：GDN Fast Front

- 统一开关 `VLLM_ASCEND_GDN_FAST_FRONT`（未设置/0 走官方路径）。
- PR-3A（`ops/gdn.py`）：`core_attn_out` 使用 `torch.empty` 分配，
  在 `_forward_core` 写完 `[:num_actual_tokens]` 后，若
  `num_actual_tokens < core_attn_out.shape[0]`，对尾部 `.zero_()`；
  当 batch capture size 精确命中（decode M=1..6）时为 no-op，不产生 ZerosLike kernel。
- PR-3B（`ops/triton/fused_gdn_gating.py` + `ops/gdn.py`）：
  - 开 fast front 时跳过 `b/a.contiguous()`，直接把 `ba` 的列切片视图传入 kernel，
    消除 96×`Slice(4,96)`；
  - 新 `fused_gdn_gating_fast_kernel` 接受 `stride_a_m/stride_b_m`，
    `BLK_HEADS=next_pow2(num_heads)`（Qwen3.8 为 64，一次列块覆盖 48 heads），
    A_log/dt_bias/-exp(A_log) 在 kernel 内只加载/计算一次；
  - 网格：batch<=64 时 `BLK_BATCHES=next_pow2(batch)`、`grid=(1,1)`（单 program）；
    batch>64 时 `BLK_BATCHES=64`、`grid=(cdiv(batch,64),1)`；
  - 数值验证：M∈{1,4,6,32,4096,16384} 对官方 kernel `max|Δg|=0`、beta 逐位一致；
    M=16384 host-loop 47.6→38.2 us/call。

## 3. 启动参数与开关矩阵
| 开关 | official | opti |
| :--- | :--- | :--- |
| `VLLM_MTP_FRSPEC_VOCAB_PATH` | `""` | `pr1_frspec/vocab/frspec_vocab_32768.pt` |
| `VLLM_ASCEND_GDN_FAST_FRONT` | `0` | `1` |
| `num_speculative_tokens` | 3（DP1 对比 Opti 用 5；DP2/batch4 对比两臂均为 3） | 同左 |
| 其他服务端参数 | `server_tp1_opti.sh` 统一配置 | 相同 |

## 4. 未实现 PR
PR-2 / PR-3C / PR-3D / PR-4 的设计、门禁与回滚方案见
`docs/SPEC_TP1_NO_QUANT_OPTI.md` §2.4。
