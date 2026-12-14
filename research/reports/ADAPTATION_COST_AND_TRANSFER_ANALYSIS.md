# Adaptation Cost and Bidirectional Cross-LLM Transfer Analysis

**Status: COMPLETE / PASS**  
**Analysis date:** 2026-11-19  
**Scope:** Cached offline diagnostics only; no LLM inference, encoder training, or Test-driven hyperparameter selection.

## 1. Protocol

The reverse transfer mirrors the established Gemma 12B→31B diagnostic. A donor router is first fixed using the donor model's 50-question gain memory and its 25-question Validation-selected configuration. Its 150 saved Test decisions are then applied unchanged to the target model's cached A/B/C outcomes. Target Test outcomes are accessed only after the decision is fixed.

- MiniLM 31B donor configuration: cosine, `K=10`, uniform weighting.
- T5 probability 31B donor configuration: cosine, `K=10`, inverse-distance weighting.
- Tie order: A < B < C; inverse-distance epsilon: `1e-6`.
- Target Test set: the same 150 frozen HotpotQA IDs.
- Reverse transfer is a supplemental/post-hoc diagnostic; it did not alter any router.

## 2. Bidirectional transfer results

| Evaluation LLM | Gain-memory source | Representation | F1 (%) | EM (%) | Retrieval | LLM calls | Tokens | Cached latency (s) | A/B/C |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 12B | 12B matched | MiniLM | 35.45 | 25.33 | 6.67 | 7.44 | 22,710.3 | 12.60 | 13/35/102 |
| Gemma 12B | 31B→12B | MiniLM | **40.37** | **29.33** | 8.99 | 9.97 | 30,516.4 | 16.94 | 6/3/141 |
| Gemma 12B | 12B matched | T5 probability | **38.77** | **27.33** | 8.48 | 9.42 | 28,871.9 | 16.18 | 7/9/134 |
| Gemma 12B | 31B→12B | T5 probability | 37.21 | 26.00 | 6.76 | 7.76 | 23,319.9 | 13.28 | 45/0/105 |
| Gemma 31B | 31B matched | MiniLM | **53.93** | **42.67** | 7.26 | 8.24 | 25,418.0 | 20.09 | 6/3/141 |
| Gemma 31B | 12B→31B | MiniLM | 48.75 | 38.00 | 5.49 | 6.26 | 19,210.6 | 13.88 | 13/35/102 |
| Gemma 31B | 31B matched | T5 probability | **52.06** | **40.67** | 5.45 | 6.45 | 19,460.7 | 15.87 | 45/0/105 |
| Gemma 31B | 12B→31B | T5 probability | 51.36 | 40.00 | 6.89 | 7.83 | 24,118.7 | 17.05 | 7/9/134 |

The transfer effect is asymmetric. For MiniLM, 31B→12B exceeds the 12B-matched router by 4.93 F1 points (paired 95% bootstrap CI `[0.73, 9.35]`), while 12B→31B is 5.17 points below the 31B-matched router (matched-minus-transfer CI `[2.23, 8.55]`). For T5 probability features, transfer is 1.56 points below matched on 12B (transfer-minus-matched CI `[-6.74, 3.73]`) and 0.70 below matched on 31B (matched-minus-transfer CI `[-4.67, 6.29]`). These supplemental intervals are descriptive multiple comparisons, not a basis for router selection.

The donor action distributions explain part of the resource shift without establishing causality: the 31B MiniLM donor selects C 141 times, whereas the 12B MiniLM donor selects C 102 times. T5 donors select C 105 and 134 times, respectively. A transferred router therefore inherits the donor's retrieval intensity exactly.

## 3. One-time shared preparation

These costs are shared and are **not** charged again for every target LLM:

- T5-Small preparation: one HotpotQA-only fine-tuning run, 48.076 seconds of recorded CPU training-loop time, followed by checkpoint freezing. This excludes unrecorded environment setup and data preparation.
- T5 probability features: the measured first 50-question Calibration extraction took 0.860 seconds; a repeat took 0.367 seconds. The shared online feature benchmark is 0.007092 seconds/question.
- MiniLM: no project-specific encoder training. The measured 50-question Calibration embedding batch took 0.170 seconds. Online embedding plus KNN timing is 0.000812 seconds/question in the 12B audit and 0.000923 seconds/question in the 31B audit.

No dedicated wall-clock measurement isolates memory serialization/construction, so no unsupported value is assigned to it.

## 4. Offline model-specific calibration cost

Each target model requires 50 A, 50 B, and 50 C question–strategy evaluations. Strategy C expands into multiple LLM and retrieval calls.

| Model | Strategy | Questions | LLM calls | Retrieval calls | Input tokens | Output tokens | Total tokens | Summed latency (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12B | A | 50 | 50 | 0 | 74,396 | 2,768 | 77,164 | 119.21 |
| 12B | B | 50 | 50 | 50 | 152,784 | 2,494 | 155,278 | 95.88 |
| 12B | C | 50 | 542 | 492 | 1,651,905 | 18,028 | 1,669,933 | 907.35 |
| **12B** | **Total** | **150** | **642** | **542** | **1,879,085** | **23,290** | **1,902,375** | **1,122.45** |
| 31B | A | 50 | 50 | 0 | 74,396 | 2,796 | 77,192 | 75.29 |
| 31B | B | 50 | 50 | 50 | 152,784 | 3,318 | 156,102 | 97.89 |
| 31B | C | 50 | 435 | 385 | 1,320,357 | 21,788 | 1,342,145 | 1,018.60 |
| **31B** | **Total** | **150** | **535** | **435** | **1,547,537** | **27,902** | **1,575,439** | **1,191.78** |

The latency column is the sum of recorded per-question inference latency—an inference-time-equivalent estimate. Actual elapsed wall-clock calibration time is unavailable and could differ because of concurrency, queueing, retries, and orchestration.

![Calibration cost breakdown](../results/analysis/adaptation_cost_and_transfer/figures/calibration_cost_breakdown.svg)

## 5. Online quality and cost

| Model | Method | F1 (%) | EM (%) | Retrieval | LLM calls | Input tokens | Output tokens | Total tokens | Cached latency + router (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12B | Always C | 39.09 | 28.00 | 9.49 | 10.49 | 31,854.1 | 336.3 | 32,190.4 | 17.865 |
| 12B | T5 Direct | 36.57 | 26.67 | 2.65 | 3.03 | 8,943.5 | 111.2 | 9,054.7 | 5.327 |
| 12B | MiniLM-KNN | 35.45 | 25.33 | 6.67 | 7.44 | 22,468.4 | 241.9 | 22,710.3 | 12.597 |
| 12B | T5-KNN | 38.77 | 27.33 | 8.48 | 9.42 | 28,566.3 | 305.6 | 28,871.9 | 16.192 |
| 31B | Always C | 53.36 | 42.00 | 7.72 | 8.72 | 26,542.6 | 399.9 | 26,942.5 | 21.019 |
| 31B | T5 Direct | 41.80 | 31.33 | 2.31 | 2.69 | 7,953.4 | 132.0 | 8,085.4 | 5.666 |
| 31B | MiniLM-KNN | 53.93 | 42.67 | 7.26 | 8.24 | 25,034.9 | 383.1 | 25,418.0 | 20.087 |
| 31B | T5-KNN | 52.06 | 40.67 | 5.45 | 6.45 | 19,165.9 | 294.8 | 19,460.7 | 15.874 |

Cached latency is selected-strategy latency plus the separately measured local router overhead. It is not a live end-to-end deployment benchmark. Token totals are not USD, GPU energy, or hardware cost.

![Quality versus online tokens](../results/analysis/adaptation_cost_and_transfer/figures/quality_vs_online_tokens.svg)

## 6. Break-even analysis

Primary break-even charges the complete model-specific A/B/C calibration outcome collection once. Shared encoder training/download and already reusable question features are not double-counted. Token break-even assigns no tokens to local routing; latency break-even adds measured online feature/KNN overhead.

| Model | Method vs Always C | Token break-even | Latency-equivalent break-even | F1 difference vs C |
|---|---|---:|---:|---:|
| 12B | MiniLM-KNN | 201 queries | 214 queries | -3.65 pp |
| 12B | T5-KNN | 574 queries | 671 queries | -0.32 pp |
| 31B | MiniLM-KNN | 1,034 queries | 1,280 queries | +0.57 pp |
| 31B | T5-KNN | 211 queries | 232 queries | -1.30 pp |

All four KNN/baseline pairs are more expensive per online question than T5 Direct in both token and latency units; therefore **no finite break-even against T5 Direct** exists under these assumptions. The relevant comparison is answer quality versus additional cost: relative to Direct, T5-KNN gains 2.21 F1 points on 12B and 10.26 on 31B; MiniLM changes F1 by -1.12 and +12.13 points, respectively.

Between representations, 12B MiniLM is cheaper online but 3.33 F1 points below T5-KNN. On 31B, T5-KNN uses fewer tokens and latency, while MiniLM is 1.87 points higher in observed F1. Existing paired intervals cross zero for both representation comparisons; this does not prove equivalence.

![Total latency-equivalent cost](../results/analysis/adaptation_cost_and_transfer/figures/total_cost_vs_future_questions.svg)

## 7. Reproduction and artifacts

```bash
.venv-calibration/bin/python -m research.experiments.calibration.evaluate_gemma12b_transfer
.venv-calibration/bin/python -m research.experiments.calibration.analyze_adaptation_cost_and_transfer
.venv-calibration/bin/python -m research.experiments.calibration.validate_adaptation_cost_and_transfer
.venv-calibration/bin/python -m unittest \
  research.experiments.calibration.test_minilm_knn \
  research.experiments.calibration.test_probability_knn
```

Machine-readable outputs:

- `research/results/calibration/cross_llm_gemma12b/`
- `research/results/analysis/adaptation_cost_and_transfer/analysis_summary.json`
- `research/results/analysis/adaptation_cost_and_transfer/validation.json`
- `research/results/analysis/adaptation_cost_and_transfer/offline_calibration_cost.csv`
- `research/results/analysis/adaptation_cost_and_transfer/online_method_costs.csv`
- `research/results/analysis/adaptation_cost_and_transfer/break_even_results.csv`
- `research/results/analysis/adaptation_cost_and_transfer/bidirectional_transfer_comparison.csv`

Source hashes are recorded in the two transfer summaries and `analysis_summary.json`. Monetary cost is deliberately omitted because no verified NRP billing rate or applicable input/output token pricing policy is available.
