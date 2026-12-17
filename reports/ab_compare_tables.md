# Official vs Opti AISBench 性能对比（Qwen3.8-27B，TP=1，DP=1，batch=1，30 prompts）

| Case | Arm | hit_rate | Output tok/s | TTFT avg ms | TPOT avg ms | ITL avg ms | accept_rate | accept_len | failed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k | official | 0.8906 | 159.96 | 1307.4 | 5.00 | 19.70 | 0.9903 | 3.971 | 0 |
| 64k | opti | 0.8906 | 216.21 | 1301.6 | 3.40 | 18.20 | 0.8918 | 5.459 | 0 |
| 128k | official | 0.8984 | 117.71 | 3234.3 | 5.30 | 21.10 | 0.9932 | 3.980 | 0 |
| 128k | opti | 0.8984 | 145.87 | 3270.2 | 3.70 | 20.00 | 0.8994 | 5.497 | 0 |

## Deltas (opti vs official)
| Case | ΔTPOT | ΔTPOT% | ΔITL | ΔITL% | ΔTTFT | ΔOutput% | Δaccept_len |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k | -1.60 ms | -32.0% | -1.50 ms | -7.6% | -5.8 ms | +35.2% | +1.488 |
| 128k | -1.60 ms | -30.2% | -1.10 ms | -5.2% | +35.9 ms | +23.9% | +1.517 |
