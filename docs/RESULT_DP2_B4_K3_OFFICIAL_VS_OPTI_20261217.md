# DP=2 batch=4 K=3 固定：Official vs Opti AISBench 对比结果

日期：2026-12-17
环境：Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`，W8A8 MXFP8，lm_head BF16），
Ascend950DT NPU6+NPU7（DP=2，TP=1），CANN 9.2.1，vLLM 0.30.0，
vllm-ascend 0.30.1.dev61+gf793d4821。

## 1. 对比条件
- **两臂 Draft 提议 token 数一致：K=3**（`num_speculative_tokens=3`）。
- **DP=2、batch=4、NPU6+NPU7**；64K PC90 与 128K PC90 两个场景，各 30 prompts，
  输出 1024，prefix_cache warmup target_hit_rate=0.9，block_size=2048，
  theoretical_hit_rate=0.90625。
- Official：`VLLM_MTP_FRSPEC_VOCAB_PATH=""`，`VLLM_ASCEND_GDN_FAST_FRONT=0`。
- Opti：`VLLM_MTP_FRSPEC_VOCAB_PATH=tp1_opti/pr1_frspec/vocab/frspec_vocab_32768.pt`，
  `VLLM_ASCEND_GDN_FAST_FRONT=1`（PR-1 FR-Spec + PR-3A/3B GDN fast front）。
- 其余服务端参数与上一轮 DP1/batch1 测试一致：mxfp8 KV cache、prefix caching、
  max-model-len 153600、max-num-batched-tokens 16384、max-num-seqs 32、
  gpu-mem 0.90、FULL_DECODE_ONLY、cudagraph_capture_sizes=[1,2,3,4,5,6,8,12,16,24,32,48,64,128]、
  async-scheduling、weight_nz_mode=2、enable_cpu_binding=true、VLLM_USE_FASTOKENS=0。
- 场景文件（新 prepare，DP=2/batch=4）：
  - `tp1_opti/configs/scenario_dp2_b4_64k_30.json`
  - `tp1_opti/configs/scenario_dp2_b4_128k_30.json`
  - 语料因原 `gsm8k/test.jsonl` 路径缺失，用已有 prepared prompt 中提取的 87 条
    GSM8K 问题重建；两臂共用同一套 prepared 工件。

## 2. AISBench 结果（DP=2, batch=4, K=3, 30 prompts）

| Case | Arm | hit_rate | Output tok/s | TTFT avg ms | TPOT avg ms | ITL avg ms | accept_rate | accept_len | failed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K PC90 | official | 0.8812 | 469.07 | 1718.8 | 6.40 | 25.50 | 0.9943 | 3.983 | 0 |
| 64K PC90 | opti | 0.8812 | 503.98 | 1574.5 | **6.10** | 23.90 | 0.9857 | 3.957 | 0 |
| 128K PC90 | official | 0.8974 | 309.28 | 4489.7 | 8.30 | 33.10 | 0.9951 | 3.985 | 0 |
| 128K PC90 | opti | 0.8974 | 332.59 | 3988.4 | **7.90** | 31.60 | 0.9958 | 3.988 | 0 |

### Deltas (opti vs official)
| Case | ΔTPOT | ΔITL | ΔTTFT | ΔOutput | Δaccept_len |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 64K PC90 | **-0.30 ms (-4.7%)** | -1.60 ms (-6.3%) | -144.3 ms (-8.4%) | +7.4% | -0.026 |
| 128K PC90 | **-0.40 ms (-4.8%)** | -1.50 ms (-4.5%) | -501.3 ms (-11.2%) | +7.5% | +0.002 |

说明：
- 两臂命中率完全一致（0.8812 / 0.8974），failed=0。
- T=0 5 条 prompt official vs opti 输出逐字一致（PASS）。
- 固定 K=3 后，opti 相对 official 的 TPOT 降低 4.7%~4.8%，ITL 降低 4.5%~6.3%，
  Output 提升 7.4%~7.5%，accept_rate 基本持平（98.6%~99.6%）。
- TTFT 两臂差异（-8.4% / -11.2%）来自运行间波动/DP 调度，prefill 路径与算子配置
  未改动，不应归因为 opti 优化收益。

## 3. 复现
```bash
cd /home/s00910136/megaffn_opti
bash tp1_opti/common/cleanup_npu.sh 6,7
bash tp1_opti/scripts/run_ab_compare_dp2_b4_k3.sh 6,7 2 "official opti"
python3 tp1_opti/scripts/collect_ab_compare.py \
  --raw-dir tp1_opti/reports/raw_dp2_b4_k3 --out-prefix dp2_b4_k3_ \
  --title "Official vs Opti AISBench 性能对比（Qwen3.8-27B，TP=1，DP=2，batch=4，K=3，PC90，30 prompts）"
python3 tp1_opti/scripts/compare_correctness.py \
  --raw-dir tp1_opti/reports/raw_dp2_b4_k3 \
  --out-report tp1_opti/reports/correctness_t0_dp2_b4_k3_report.md
```

原始结果：`tp1_opti/reports/raw_dp2_b4_k3/`；
日志：`tp1_opti/logs/dp2_b4_k3/`；
汇总：`tp1_opti/reports/dp2_b4_k3_ab_compare_summary.csv`、
`tp1_opti/reports/dp2_b4_k3_ab_compare_tables.md`。
