# Step 1 source findings (actual installed tree on this host)

IMPORTANT ENVIRONMENT NOTE
- Host: 195-121-4-20 (openEuler 24.03, Python 3.11.6), 8x Ascend950DT 98304 MB each (symmetric).
- vLLM: 0.34.0 (`/usr/local/lib64/python3.11/site-packages/vllm`).
- vllm-ascend: `0.19.1rc2.dev4364+gd610a1b53.d20261215`, editable from
  `/home/tmp/qsa-src-1215b/vllm_ascend`.
- Old paths assumed by the guide (`vllm_ascend.spec_decode.*`, `qwen3_5` GDN in
  vllm_ascend, `QuantFlashAttn` class, 64-layer vllm 0.30 layout) do not exist in
  this newer tree.  Answers below use the actual installed source.
- The editable vllm-ascend tree shipped a cp312 C extension only; a cp311 build of
  `vllm_ascend_C` was compiled into
  `/home/s00910136/megaffn_opti/build_vllm_ascend_C_py311` and installed as
  `/home/tmp/qsa-src-1215b/vllm_ascend/vllm_ascend_C.cpython-311-aarch64-linux-gnu.so`
  so that `enable_custom_op()` is True.
- `VLLM_USE_FASTOKENS=1` fails (package `fastokens` absent).  Local server copy
  `diag_tp1_20261216/tools/prod_server_local.sh` is identical to
  `native_QMAQ_C1a/bench/prod_server.sh` except `VLLM_USE_FASTOKENS=0` and fixed HERE.

## Q1. GDN kernels and Slices

### Which GDN ops are called
- `vllm_ascend/attention/gdn.py:24-28` imports `causal_conv1d_fn`,
  `causal_conv1d_update`, `recurrent_gated_delta_rule` from `fla_npu.ops.ascendc`.
- Qwen3.5 decoder instantiates `QwenGatedDeltaNetAttention` with
  `gqa_interleaved_layout=False` (`vllm/model_executor/models/qwen3_5.py:147-154`);
  vllm-ascend patches `forward`, `_forward_core` (and init) onto that class:
  `vllm_ascend/patch/worker/patch_qwen3_5.py:407-427`; `forward` is
  `vllm_ascend/attention/gdn.py:530-615`, `_forward_core` is `:617-…`.
- Decode convolution: `causal_conv1d_update` (fla_npu) at `gdn.py:843-854`
  (non-spec decode) and `causal_conv1d_update_varlen`/`causal_conv1d_update`
  at `:713-730` (spec-decode path); prefill convolution `causal_conv1d_fn`
  at `:771-787,825-837`.
- Decode recurrence: `recurrent_gated_delta_rule` (fla_npu) at `gdn.py:1015-1029`
  (non-spec decode) and `:1203-1218`; spec-decode path uses either
  `fused_recurrent_gated_delta_rule` (vllm third_party Triton, `:965-978`) or
  `recurrent_gated_delta_rule` (fla_npu, `:980-996`).
- Prefill recurrence dispatch (`gdn.py:1063-1190`):
  - `fla_npu` `chunk_gated_delta_rule_fwd` via `DeviceOperator.fla_gdn_prefill`
    when `HardwareCapability.FLA_GDN_PREFILL` is supported (`:1071-1074`,
    `:1100-1132`; helper `_get_fla_gdn_prefill_op` at `:64-71`).
  - CANN native `torch_npu.npu_chunk_gated_delta_rule` via
    `_chunk_gated_delta_rule_fused` (`:433-487`) when probe succeeds
    (`_probe_fused_chunk` `:377-422`, dispatch `:1078-1083,1133-1154`).
  - Triton `vllm_ascend.ops.triton.fla.chunk.chunk_gated_delta_rule` fallback
    (`gdn.py:54`, `:1175`).
  Which branch ran on this machine is confirmed by the profile (see 02b).

### Slice sites (decode)
- GDN forward projection split/chunk (per GDN layer):
  `mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)` at `gdn.py:559`;
  `b, a = self._split_ba_for_tp(ba)` -> `ba.chunk(2, dim=-1)` at `gdn.py:492`
  (called `:562`).  `in_proj_qkvz` and `in_proj_ba` are both called at `:555,561`.
- Core recurrent path reshaping:
  - `_forward_core` `mixed_qkv/b/a[:num_actual_tokens]` at `gdn.py:660-662`.
  - `_rearrange_decode_qkv` `mixed_qkv.split((key_dim,key_dim,value_dim), dim=-1)`
    at `gdn.py:339`, called `:860-867` (spec) and `:877-884` (non-spec decode).
  - `_split_head_first_conv_output` split at `gdn.py:319` (prefill/mixed only).
- Full-attention (16 layers):
  - Qwen3.5 mrope path uses fused
    `torch.ops.vllm.triton_split_qkv_rmsnorm_mrope` (`patch_qwen3_5.py:133-160`,
    installed as `Qwen3NextAttention.forward` at `:398`), so no qkv.split.
  - C8-MXFP attention slices `query[:num_actual_tokens]`,
    `key[:num_actual_tokens]`, `value[:num_actual_tokens]` and
    `slot_mapping[:num_actual_tokens]` at
    `vllm_ascend/attention/attention_c8_mxfp.py:891-908,824`.
- Exact per-step Slice count attributed to the decode profile is in 02b output.

## Q2. Full attention: QFA (QuantFlashAttn), QKV/RoPE/KV cache, Split-KV

- Attention backend: `kv-cache-dtype mxfp8` swaps the attention layer impl to
  `AscendC8MXFPAttentionBackend` / `AscendC8MXFPAttentionBackendImpl` in
  `vllm_ascend/quantization/methods/kv_cache/mxfp_c8.py:51-95`
  (`_quantize_input`: `:97-109` is activation quant for linear, see Q4).
- QKV projection + split + QK RMSNorm + RoPE:
  `vllm/model_executor/models/qwen3_next.py:408-468` (`_project_qkv_gate`:
  split at `:449-451`, QK norm `:461-466`, `rotary_emb` `:467`);
  vllm-ascend overrides forward with the fused mrope kernel in
  `patch_qwen3_5.py:134-185`: `q_weight=1.0+q_norm.weight`,
  `k_weight=1.0+k_norm.weight`, `cos_sin=cos_sin_cache[positions]`
  (`:140`), `triton_split_qkv_rmsnorm_mrope` (`:146-159`),
  `attn_output_gate` multiply (`:178-180`).
- Attention call: `vllm_ascend/attention/attention_c8_mxfp.py`:
  - `forward` (`:849-921`) dynamically MX-quantizes Q (`:891-894`), K
    (`:900-903`), and statically quantizes V with checkpoint per-channel scale
    (`:905-915`), then `reshape_and_cache` (`:917`) and `_forward_mxfp8_attention`.
  - `reshape_and_cache` (`:815-847`): PA_NZ packet-packed scatter via
    `scatter_mxfp_pa_nz_kv_cache` (`:831-837`, wraps
    `torch_npu.npu_scatter_pa_kv_cache` in
    `vllm_ascend/attention/attention_c8_mxfp.py:299-307`) and K scale scatter
    `scatter_mxfp_k_scale_cache` (`:841-846`).
  - QFA main op: `cann_ops_transformer.ops.quant_flash_attn` called at
    `attention_c8_mxfp.py:680-710` (quant_mode=1 MXFP8, layouts TND/PA_NZ/TND,
    `max_seqlen_kv=-1`, `win_left/right=-1`, `return_softmax_lse=False`).
  - QFA metadata op: `quant_flash_attn_metadata` at `:586-604`; cached per step
    by `(num_heads,num_kv_heads,head_size,max_seqlen_q,mask_mode,layout_q_descale)`
    `:570-579`; `cu_seqlens_q`/`seqused_kv` derived on device once per step
    (`_qfa_step_lengths`, called `:760`).
  - Mask/kernel template: `mask_mode = NO_MASK if max_seqlen_q==1 else CAUSAL`
    (`:766-771`); test/X-splitting not needed: `_forward_mxfp8_attention`
    docstring `:726-735` says one QFA call per step for whole batch
    (prefill+decode alike) because causal mask covers decode.
  - Q scale layout selects prefill/decode QFA template:
    `_qfa_query_scale_for_layout` (`:617-646`): TND if
    `num_kv_heads==0 or query_scale.shape[1] % num_kv_heads != 0` or
    `group_size * max_seqlen_q > 80` (`QFA_QSCALE_N2TGD_MAX_G_TIMES_QS=80`,
    defined `:463-465`); otherwise N2TGD.
  - Block/page size: C8-MXFP backend advertises kernel block size 512
    (`get_supported_kernel_block_sizes` returns `[512]`,
    `attention_c8_mxfp.py:395-401`), PA_NZ packet layout (K|K_scale|V|V_scale).
  - Split-KV: there is **no explicit split_kv/split-KV parameter** in the
    installed quant_flash_attn / quant_flash_attn_metadata wrappers
    (`cann_ops_transformer/ops/attention/quant_flash_attn/quant_flash_attn.py`);
    the metadata op allocates a schedule sized by
    `_calculate_max_schedule_size(batch_size,num_heads_q)` with
    `METADATA_STRIDE=16`, `batch_size*num_heads_q*(aic+aiv)` sections
    (`quant_flash_attn.py:85-110`).  The old vllm-0.30 "Split-KV" knobs are
    absent in this vLLM 0.34 / vllm-ascend tree.

## Q3. MTP draft loop and lm_head call position

- Qwen3.5 MTP model: `vllm/model_executor/models/qwen3_5_mtp.py`.
  - `lm_head` / `logits_processor`: `:219-252` (`ParallelLMHead` at `:238-247`,
    `LogitsProcessor` at `:252`).
  - `Qwen3_5MultiTokenPredictor.forward`: `:148-204` (embed + pre-FC norms +
    concat + fc + one MTP decoder layer indexed by
    `spec_step_idx % num_mtp_layers` + final norm); vllm-ascend replaces it with
    `qwen3_5_mtp_forward` at `patch_qwen3_5.py:312-361` (same structure).
  - `compute_logits`: `qwen3_5_mtp.py:303-308` -> 
    `self.logits_processor(self.lm_head, hidden_states)`.
  - `get_top_tokens`: `:310-316` -> `LocalArgmaxMixin.get_top_tokens`.
- Speculator path (vLLM 0.34 new spec_decode):
  - `AscendMTPSpeculator` (`vllm_ascend/worker/v2/spec_decode/mtp/speculator.py:22-26`)
    inherits `AscendTargetDependentARSpeculator` + `MTPSpeculator`.
  - `propose` in `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:103-269`;
    Ascend override in
    `vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py:263-335`.
  - Draft step 0: `_prefill` calls `self.sample_draft(...)` at
    `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:375-382`.
  - Draft steps 1..K-1: `_multi_step_decode` loop at
    `vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py:227-274`
    (`for step in range(1, num_speculative_steps)` `:242`), each calls `_decode`
    whose `sample_draft` is at
    `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:416-426`.
    Ascend override `_multi_step_decode` at
    `vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py:479-510`
    (FULL cudagraph replays the whole multi-step graph once).
  - `sample_draft`: `vllm/v1/worker/gpu/spec_decode/speculator.py:582-625`;
    it calls `compute_draft_logits` (`:597`), defined at `:572-575` as
    `self.model.compute_logits(hidden_states)`.
  - lm_head launch: `Qwen3_5MTP.compute_logits` -> `LogitsProcessor`
    `_get_logits` (`logits_processor.py:180-199`) -> `_apply_head` (`:136-178`):
    `lm_head.quant_method.apply(lm_head, hidden_states, bias=...)` at `:144-146`
    (unquantized BF16 lm_head -> `UnquantizedEmbeddingMethod`/`linear`), or
    `F.linear` cast path `:174-178`.  `head_dtype` is model dtype by default.
  - Ascend lmhead-TP mixin `compute_draft_logits`:
    `vllm_ascend/worker/v2/spec_decode/lmhead_tp_utils.py:80-92`.
- FR-Spec / early-stop hooks: `spec_step_idx` is passed to
  `Qwen3_5MTP.compute_logits` but currently unused; every draft step computes
  logits over full `vocab_size=248320`.  No vocabulary mask / FR-Spec cutoff /
  early stop exists in these paths.  A patch point for Draft FR-Spec is
  `LogitsProcessor._apply_head` / `Qwen3_5MTP.compute_logits` (or wrap
  `self.lm_head` weights/lm_head slice); early stop would need changes in
  `sample_draft`/`_multi_step_decode`.

## Q4. Prefix-cache 2048 alignment and norm+MX-quant fusion miss

### 2048 block alignment
- `MambaModelConfig.verify_and_update_config`
  (`vllm/model_executor/models/config.py:1085-1123`) sets `mamba_cache_mode="align"`
  and `mamba_block_size=cache_config.block_size` when prefix caching is enabled.
- `Platform._align_hybrid_block_size` (`vllm/platforms/interface.py:950-1140`):
  computes `mamba_page_size` from model mamba state shapes/dtypes and
  `attn_page_size_1_token` from `FullAttentionSpec`/backend customize_spec;
  `kernel_block_alignment_size = max(min(backend_cls.get_supported_kernel_block_sizes()),
  cache_config.block_size)`; with mamba align also lcm with checkpoint alignment;
  `attn_block_size = kernel_block_alignment_size * cdiv(mamba_page_size,
  kernel_block_alignment_size * attn_page_size_1_token)` then rounded by
  `backend_block_alignment` (`:1056-1100`), sets `cache_config.block_size`
  (`:1102-1109`) and `mamba_block_size = block_size` (`:1111-1112`).
- For Qwen3.5 + C8-MXFP: C8 backend reports kernel block 512
  (`attention_c8_mxfp.py:395-401`), Qwen3.5 has 48 GDN layers
  (`MambaSpec` page size formula in `mamba_state_alignment`/`MambaSpec`), and
  at runtime vLLM logs the selected block size; server log line starting
  "Setting attention block size to ... tokens" records the actual value.
- vllm-ascend override `NPUPlatform._align_hybrid_block_size` at
  `vllm_ascend/platform.py:668-711`; `update_block_size_for_backend` at
  `vllm_ascend/platform.py:712-760`.

### Why AddRMSNormDynamicMXQuantPattern misses the 48 GDN inputs
- Pattern: `vllm_ascend/compilation/passes/norm_quant_fusion_pass.py:317-361`
  matches `torch.ops.npu.npu_add_rms_norm(x, residual, weight, eps)` followed by
  a single `torch.ops.npu.npu_dynamic_mx_quant(out0, dst_type=float8_e4m3fn)`
  with output `(q, scale, residual)`; registered for eps in [1e-5,1e-6] at
  `:453-465` when `HardwareCapability.DYNAMIC_MX_QUANT_FUSION` is supported
  and `enable_custom_op()` true (`RMSNormDynamicMXQuantPattern` also registered
  for residual-less RMSNorm at `:364-401`).
- Each layer's `input_layernorm` / `post_attention_layernorm` are
  `Qwen3_5RMSNorm = GemmaRMSNorm` (`qwen3_5.py:46,186-191`);
  on Ascend `GemmaRMSNorm` maps to `AscendGemmaRMSNorm`
  (`vllm_ascend/utils.py:968-988`, `:941,987`), whose residual path is
  `torch_npu.npu_add_rms_norm(x, residual, 1.0+self.weight, eps)`
  (`vllm_ascend/ops/layernorm.py:115-129`, line 124).
- Linear activation quant: `AscendW8A8MXFP8DynamicLinearMethod._quantize_input`
  calls `torch_npu.npu_dynamic_mx_quant` (`w8a8_mxfp8.py:97-109`), invoked from
  `apply` (`:126-149`); `scale_alg` is `MAX_EXPONENT=0`
  (`quantization/utils.py:49-88`), matching the pattern's default.
- Why GDN layers miss: in `AscendGatedDeltaNetAttention.forward`
  (`gdn.py:530-615`), for Qwen3.5 (`gqa_interleaved_layout=False`) the same
  normalized `hidden_states` is fed to **two** quantized linear projections:
  `in_proj_qkvz` (`:555`) and `in_proj_ba` (`:561`), each independently calling
  `_quantize_input` -> two `npu_dynamic_mx_quant` users of the norm output.
  `torch._inductor.pattern_matcher`'s default `CallFunction` pattern requires
  exactly one user (`users=1`; `pattern_matcher.py:546,602-606`), so the
  single-output replacement cannot match when the norm output fans out to 2
  quantize nodes.  By contrast:
  - full-attention layers (16): `input_layernorm` output goes to one
    `qkv_proj` (`qwen3_next.py:475-477`) -> fused;
  - all 64 layers' `post_attention_layernorm` output goes to one merged
    `gate_up_proj` in `Qwen2MoeMLP` (`qwen2_moe.py:77-124`, `gate_up_proj` L92-99,
    forward L116-124) -> fused.
  Hence 16 + 64 = 80 fused norms and 48 GDN input norms unfused
  (also layer 0 input_layernorm residual=None uses
  `DeviceOperator.npu_gemma_rms_norm` at `layernorm.py:127`, not the add pattern).
  Expected counts to verify against the profile: fused norm+MXquant 80/step,
  raw add_rms_norm + dynamic_mx_quant for 48 GDN inputs.
