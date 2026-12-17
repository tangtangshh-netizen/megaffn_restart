# Official vs Opti AISBench 性能对比（Qwen3.8-27B，TP=1，DP=2，batch=4，K=3，PC90，30 prompts）

| Case | Arm | hit_rate | Output tok/s | TTFT avg ms | TPOT avg ms | ITL avg ms | accept_rate | accept_len | failed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k | official | 0.8812 | 469.07 | 1718.8 | 6.40 | 25.50 | 0.9943 | 3.983 | 0 |
| 64k | opti | 0.8812 | 503.98 | 1574.5 | 6.10 | 23.90 | 0.9857 | 3.957 | 0 |
| 128k | official | 0.8974 | 309.28 | 4489.7 | 8.30 | 33.10 | 0.9951 | 3.985 | 0 |
| 128k | opti | 0.8974 | 332.59 | 3988.4 | 7.90 | 31.60 | 0.9958 | 3.988 | 0 |

## Deltas (opti vs official)
| Case | ΔTPOT | ΔTPOT% | ΔITL | ΔITL% | ΔTTFT | ΔOutput% | Δaccept_len |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k | -0.30 ms | -4.7% | -1.60 ms | -6.3% | -144.3 ms | +7.4% | -0.026 |
| 128k | -0.40 ms | -4.8% | -1.50 ms | -4.5% | -501.3 ms | +7.5% | +0.002 |
