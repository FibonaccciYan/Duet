# Duet Scheme A Extended Evaluation on Ascend 910B2 (`LLaDA2.1-mini`)

## 1. Short-Context Reasoning (`Opt Dense` vs `Duet qk_tc b=256`)

| Benchmark | Samples | Metric | Opt Dense | Duet `qk_tc` (`b=256`) | Retention | Dense Gen (s / tok/s) | `qk_tc` Gen (s / tok/s) |
|:---|---:|:---|---:|---:|---:|---:|---:|
| **GSM8K** (v3.1) | 1,319 | `exact_match (flexible)` | **84.38%** | **83.62%** | **99.10%** | 2155.6s / 161.88 | 2797.7s / 124.25 |
| **MATH-500** (v2.0) | 500 | `math_verify` | **80.20%** | **67.40%** | **84.04%** | 2688.8s / 176.24 | 4387.6s / 116.10 |
| **MATH-500** (v2.0) | 500 | `exact_match (boxed)` | **67.20%** | **56.00%** | **83.33%** | 2688.8s / 176.24 | 4387.6s / 116.10 |

## 2. Extended Official LongBench Multi-Hop QA (`2wikimqa` + `musique`, `max_context_tokens=32768`)

| Method | `2wikimqa` F1 / EM (200) | `musique` F1 / EM (200) | Overall F1 / EM (400) | F1 Retention vs Dense | Gen Time (s) |
|:---|---:|---:|---:|---:|---:|
| **Opt Dense (Full KV)** | 48.75% / 40.00% | 31.17% / 19.00% | **39.96%** / 29.50% | **100.00%** | 208.9s |
| **Duet `qk_tc` `soft-256`** | 48.52% / 36.50% | 30.32% / 19.00% | **39.42%** / 27.75% | **98.65%** | 217.5s |
| **Duet `qk_tc` `strict-1024`** | 48.60% / 38.00% | 31.07% / 20.50% | **39.84%** / 29.25% | **99.69%** | 223.6s |
