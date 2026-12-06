# Standard Benchmark Report: `spark-w13-cubit` (DeepSeek-V4.1-Flash-1017)

## 1. Run Configuration
- **Timestamp**: 2026-12-05T20:56:52
- **Device**: 1x NVIDIA GB10 (None-core GPU, 121.69 GiB unified memory, macOS None)
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `DeepSeek-V4.1-Flash-1017` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **96 streams**, **2.923 req/s**, 1496.36 agg tok/s (17.55 tok/s/stream, TTFT p95 1301.33 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 143.05 / 143.05 | **136.43** | 0.267 | 163.93 / 163.93 / 163.93 | 0.01 / 32.43 / 37.19 | 115.32 | PASS |
| 16 | 16/16 | 41.45 / 38.87 | **606.88** | 1.185 | 329.94 / 334.3 / 335.09 | 0.01 / 88.86 / 92.21 | 115.36 | PASS |
| 64 | 64/64 | 21.46 / 19.08 | **1188.63** | 2.321 | 755.08 / 768.91 / 1075.4 | 0.01 / 170.68 / 177.93 | 115.39 | PASS |
| 80 | 80/80 | 19.63 / 18.26 | **1413.47** | 2.761 | 960.47 / 976.19 / 977.12 | 0.01 / 192.59 / 199.74 | 115.41 | PASS |
| 96 | 96/96 | 17.55 / 16.12 | **1496.36** | 2.923 | 850.6 / 1301.33 / 1303.46 | 0.01 / 216.43 / 224.01 | 115.42 | PASS |
| 126 | 126/126 | 14.91 / 13.77 | **1665.01** | 3.252 | 1584.48 / 1610.43 / 1612.93 | 0.01 / 246.73 / 255.92 | 115.42 | FAIL |

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **80 streams**, **1.158 req/s**, 1185.52 agg tok/s (15.85 tok/s/stream, TTFT p95 1382.17 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 118.64 / 118.64 | **116.14** | 0.113 | 177.4 / 177.4 / 177.4 | 0.02 / 29.35 / 35.16 | 115.45 | PASS |
| 16 | 16/16 | 33.19 / 31.73 | **500.92** | 0.489 | 446.64 / 450.47 / 451.65 | 0.02 / 85.53 / 89.12 | 115.43 | PASS |
| 64 | 64/64 | 17.01 / 11.72 | **928.5** | 0.916 | 1139.98 / 1152.66 / 1153.47 | 0.02 / 158.06 / 165.71 | 115.44 | PASS |
| 80 | 80/80 | 15.85 / 15.11 | **1185.52** | 1.158 | 1363.82 / 1382.17 / 1384.16 | 0.01 / 172.64 / 179.0 | 115.48 | PASS |
| 96 | 96/96 | 14.24 / 13.49 | **1269.8** | 1.240 | 1544.81 / 1566.11 / 1567.71 | 0.01 / 187.55 / 195.43 | 115.46 | FAIL |
| 126 | 126/126 | 11.81 / 11.3 | **1395.05** | 1.365 | 1730.34 / 2174.61 / 2176.59 | 0.01 / 217.84 / 225.78 | 115.47 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 36 | 264.7 | 0.136 | — | — | 114.46 | 0.02 / 27.14 | 115.45 |
| 16384 | 13793 | 15141.0 | 0.911 | 0.2225 | 97% | 131.61 | 0.01 / 32.31 | 115.49 |
| 32768 | 27654 | 16532.0 | 1.6728 | 0.2641 | 96% | 144.24 | 0.01 / 30.65 | 115.53 |
| 65536 | 55476 | 17036.0 | 3.2564 | 0.199 | 100% | 123.64 | 0.02 / 30.42 | 115.5 |
| 131072 | 110799 | 17806.1 | 6.2225 | 0.2031 | 100% | 127.35 | 0.02 / 28.77 | 115.57 |
| 262144 | 221612 | 17258.4 | 12.8408 | 0.2277 | 100% | 137.79 | 0.02 / 29.84 | 115.6 |
| 524288 | 443621 | 17192.5 | 25.8032 | 0.2272 | 100% | 122.48 | 0.02 / 30.64 | 115.64 |
| 1000000 | 846432 | 16173.7 | 52.334 | 0.2868 | 100% | 120.46 | 0.02 / 32.31 | 115.67 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 61 | 380.5 | 0.1603 | — | — | 103.55 | 0.03 / 25.92 | 115.78 |
| 16384 | 13818 | 15930.1 | 0.8674 | 0.219 | 96% | 97.04 | 0.03 / 25.86 | 115.73 |
| 32768 | 27679 | 16724.2 | 1.655 | 0.2626 | 96% | 112.1 | 0.03 / 27.11 | 115.85 |
| 65536 | 55501 | 17788.7 | 3.12 | 0.2025 | 100% | 109.12 | 0.03 / 28.03 | 115.86 |

## 3. Reasoning / Thinking Overhead (Thinking ON vs OFF)
| Mode | Mean TTFT (s) | Mean Time to First Answer Token (s) | Mean Thinking Tok | Mean Answer Tok | Mean Wall (s) |
|---|---|---|---|---|---|
| Thinking OFF | 0.1204 | 0.1204 | 0.0 | 476.0 | 3.772 |
| Thinking ON | 0.1554 | 5.1145 | 544.2 | 273.2 | 7.206 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 115.87 GiB (Alloc: 115.87 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 0/3 (near 2/3) | PASS | **66.7%** |
| 32768 | 4/4 (100.0%) | 1/3 (near 3/3) | PASS | **77.8%** |
| 65536 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
| 131072 | 4/4 (100.0%) | 0/3 (near 2/3) | PASS | **66.7%** |

### Perplexity & KL-Divergence: supported=True, PPL=1.1129, mean_NLL=0.107, KL_vs_base=None, top1_agree=None

### Structured Output & Tool Calling (native grammar: True)
| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |
|---|---|---|
| off_short | 3/3 (100.0%) | 2/2 (100.0%) |
| off_long | 3/3 (100.0%) | 2/2 (100.0%) |
| on_short | 3/3 (100.0%) | 2/2 (100.0%) |
| on_long | 3/3 (100.0%) | 2/2 (100.0%) |

### Spot Checks & Long-Output (4K-8K+) Degeneration Check
- **Spot Checks (Thinking OFF)**: 6/6 passed
- **Spot Checks (Thinking ON)**: 6/6 passed
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (145.92 tok/s, finish=length), 16-gram repeat=0.0006, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 8216 tok (151.21 tok/s, finish=length), 16-gram repeat=0.0274, max_consec_line=1 -> **PASS**

