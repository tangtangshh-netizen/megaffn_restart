# source_overlay

本目录保存本次优化修改后的完整源码文件（保持原仓库相对路径），便于直接查阅或替换；
等价的 git 补丁见 `../patches/`。

基线版本（修改前）：
- `/vllm-workspace/vllm`：vLLM 0.30.0，commit `ced6857`
- `/vllm-workspace/vllm-ascend`：vllm-ascend `0.30.1.dev61+gf793d4821`，commit `f793d4821`

修改文件：
1. `vllm/vllm/model_executor/models/qwen3_5_mtp.py`
   - PR-1 Draft BF16 FR-Spec：短表权重切片、`[M,V_short]` logits、
     `get_top_tokens` 映射、启动 self-check。
2. `vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp/speculator.py`
   - PR-1 `AscendMTPSpeculator.sample_draft` 中 local→global token 映射，
     通过 `getattr(self.model, "original_model", self.model)` 兼容 ACL Graph 捕获包装器。
3. `vllm-ascend/vllm_ascend/ops/gdn.py`
   - PR-3A `core_attn_out` 空分配 + padding 尾部清零；
   - PR-3B 开关控制删除 `b/a.contiguous()`。
4. `vllm-ascend/vllm_ascend/ops/triton/fused_gdn_gating.py`
   - PR-3B strided `fused_gdn_gating_fast_kernel` 与分发逻辑。

应用补丁：
```bash
cd /vllm-workspace/vllm
git apply /mnt/share/s00910136/megaffn_restart/patches/01_pr1_frspec_vllm_qwen3_5_mtp.patch
cd /vllm-workspace/vllm-ascend
git apply /mnt/share/s00910136/megaffn_restart/patches/02_pr1_pr3_vllm_ascend.patch
```
回滚：`git apply -R <patch>`，或将 `VLLM_ASCEND_GDN_FAST_FRONT=0` 且清空
`VLLM_MTP_FRSPEC_VOCAB_PATH` 即可退回官方行为。
