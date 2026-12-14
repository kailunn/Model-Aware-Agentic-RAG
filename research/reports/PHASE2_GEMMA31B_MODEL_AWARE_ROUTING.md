# Gemma 31B Model-Aware Offline Routing Evaluation

## Status

**READY / COMPLETE for the requested cached evaluations.** All 675 required Gemma 31B A/B/C question--strategy records are present, aligned to the frozen 50/25/150 protocol, and independently re-evaluated. The T5 Direct, model-matched MiniLM-KNN, model-matched T5 Probability-KNN, and optional 12B-to-31B transfer evaluations completed without new Gemma inference or classifier training.

## Repository and merge provenance

- Active workspace: `/Users/suzyhuang/Model-Aware-Adaptive-RAG`
- Active branch/commit at execution: `suzyhuang` / `71fa19bcc2afa48b477f8e5eb9944482d9429041`
- Latest fetched `origin/main`: `ff4273e1e5338c7ba0751cf59367cb96fb43adca`
- Merge: PR #4, `Merge pull request #4 from kailunn/robbierobertson`; parents include PR #3 main commit `5539bc73a0c330df522bec04bf2c95f40491e581`
- Tyler Tran A/B source: merged `calibration_AB.jsonl`, `validation_AB.jsonl`, and `test_AB.jsonl` exports.
- Robbie Robertson C source: designated-primary run `E1C_20261117T052753Z_7b283358` under `research/results/hotpotqa_v1/gemma31b/`.

The active workspace was dirty before this task and was not reset, switched, cleaned, merged, or committed. The merged tree was first audited via a read-only archive; the absent Gemma 31B directory was then copied byte-for-byte into the active workspace. The copied Test A/B SHA-256 is `1fc0069f85cd465093d9050bb2bbad98aa2b9ae8706f811ec3048545d27e3e22`, identical to the merged export.

Tyler's independent Strategy C execution is documented, but its raw output is not present in the merged repository. Consequently, no question-level Tyler-versus-Robbie agreement or cross-member reproducibility claim is made. The merged C inference/evaluation rows are complete; referenced raw trace files were not included in the handoff, but this does not prevent answer-metric or gain-calibration validation.

## A/B/C readiness audit

| Split | A | B | C | Total |
|---|---:|---:|---:|---:|
| Calibration | 50 | 50 | 50 | 150 |
| Validation | 25 | 25 | 25 | 75 |
| Test | 150 | 150 | 150 | 450 |
| **Total** | **225** | **225** | **225** | **675** |

Checks passed:

- exact frozen manifest IDs and ordering; 225 unique, mutually disjoint question IDs;
- no missing, duplicate, or unexpected strategy records;
- model identity `google/gemma-4-31B-it-qat-w4a16-ct` throughout;
- nonempty completed answers and metrics in `[0,1]`;
- all 675 F1/EM pairs independently recomputed with the repository DROP evaluator, with zero discrepancies;
- A/B/C aligned per question before gain construction;
- Strategy C configuration matches the established IRCoT controller (configuration hash `dff3e5d2281dc089ed4936a35da148231d5908b47f94be8d8c70c11d31d86165`); environmental/code-revision differences remain documented rather than treated as cross-member equivalence.

### Independently recomputed Test baselines

| Strategy | F1 | EM | Retrieval calls | LLM calls | Tokens | Cached latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| Always A | 34.02% | 24.67% | 0.00 | 1.00 | 1,535.1 | 1.68 |
| Always B | 33.53% | 24.67% | 1.00 | 1.00 | 3,148.9 | 1.99 |
| Always C | 53.36% | 42.00% | 7.72 | 8.72 | 26,942.5 | 21.02 |

These agree with the reference reports after rounding.

## Frozen feature readiness and leakage boundary

- Fine-tuned checkpoint: `.calibration-cache/checkpoints/t5-small-hotpotqa-silver/best_model/model.safetensors`.
- T5 probability features: 50/25/150 rows, three finite normalized values per question; IDs exactly match the frozen manifests.
- MiniLM features: 50/25/150 normalized 384-dimensional vectors with an exact manifest index.
- The Gemma 31B run reuses these question-only frozen features byte-for-byte. It does not execute T5 or MiniLM again for feature generation.
- Calibration outcomes are available only to the 50-row model-specific memory; the 25 Validation outcomes select hyperparameters; Test outcomes are joined only after decisions are fixed.

The independent artifact validator reproduced the direct T5 argmax, both Validation selections, all routed F1/EM joins, and transfer donor decisions. Sixteen core KNN/leakage/determinism unit tests also passed.

## Validation selection

| Router | Selected on Validation only | Validation F1 | Validation EM | A / B / C selections |
|---|---|---:|---:|---:|
| MiniLM-KNN | cosine, `K=10`, uniform | 76.56% | 64.00% | 0 / 1 / 24 |
| T5 Probability-KNN | cosine, `K=10`, inverse-distance | 80.56% | 68.00% | 6 / 0 / 19 |

All predefined candidates were retained in each `validation_hyperparameter_search.csv`. No Test outcome was used for selection. For matched-protocol context, Gemma 12B selected MiniLM cosine `K=5` uniform and T5 probability Euclidean `K=10` uniform on its own Validation outcomes.

## Official held-out Test results (`N=150`)

| Method | F1 | EM | Retrieval calls | LLM calls | Tokens | Cached latency (s) | A / B / C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always A | 34.02% | 24.67% | 0.00 | 1.00 | 1,535.1 | 1.68 | 150 / 0 / 0 |
| Always B | 33.53% | 24.67% | 1.00 | 1.00 | 3,148.9 | 1.99 | 0 / 150 / 0 |
| Always C | 53.36% | 42.00% | 7.72 | 8.72 | 26,942.5 | 21.02 | 0 / 0 / 150 |
| HotpotQA-only T5-Small Direct | 41.80% | 31.33% | 2.31 | 2.69 | 8,085.4 | 5.66 | 25 / 93 / 32 |
| MiniLM-KNN, 31B memory | **53.93%** | **42.67%** | 7.26 | 8.24 | 25,418.0 | 20.09 | 6 / 3 / 141 |
| T5 Probability-KNN, 31B memory | 52.06% | 40.67% | 5.45 | 6.45 | 19,460.7 | 15.87 | 45 / 0 / 105 |

The latency values are cached selected-strategy execution latencies. They are not a new live deployment measurement. Reused T5 encoder overhead is therefore not re-timed; the probability-KNN calculation itself took about `0.000069` seconds/question in this run. No API dollar cost is reported.

### Paired F1 uncertainty (2,000 fixed-seed question bootstrap samples)

- MiniLM-KNN minus Always C: `+0.0057`, 95% percentile CI `[-0.0143, +0.0257]`.
- T5 Probability-KNN minus Always C: `-0.0130`, CI `[-0.0633, +0.0396]`.
- T5 Probability-KNN minus T5 Direct: `+0.1026`, CI `[+0.0512, +0.1597]`.
- MiniLM-KNN minus T5 Probability-KNN: `+0.0187`, CI `[-0.0351, +0.0677]`.

These intervals do not support claiming that either matched KNN router improves over Always C, although both expose different quality/efficiency trade-offs.

## Optional 12B-to-31B transfer diagnostic

The 12B-selected configuration and 12B gain memory were frozen and applied to the 31B questions. The resulting strategy decisions are exactly the previously saved 12B-memory decisions; 31B outcomes were joined afterward.

| Donor memory / features | F1 | EM | Retrieval calls | LLM calls | Tokens | Cached latency (s) | A / B / C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12B MiniLM memory | 48.75% | 38.00% | 5.49 | 6.26 | 19,210.6 | 13.88 | 13 / 35 / 102 |
| 12B T5 probability memory | 51.36% | 40.00% | 6.89 | 7.83 | 24,118.7 | 17.05 | 7 / 9 / 134 |

The MiniLM transfer is `-0.0517` F1 versus matched MiniLM (CI `[-0.0855,-0.0223]`). The T5 probability transfer is `-0.0070` versus matched T5 probability (CI `[-0.0629,+0.0467]`). Reverse 31B-to-12B transfer remains pending and was not inferred from these results.

## Gemma 12B matched-protocol comparison

| Method | Gemma 12B F1 / EM | Gemma 31B F1 / EM |
|---|---:|---:|
| T5 Direct | 36.57% / 26.67% | 41.80% / 31.33% |
| MiniLM-KNN (model-selected) | 35.45% / 25.33% | 53.93% / 42.67% |
| T5 Probability-KNN (model-selected) | 38.77% / 27.33% | 52.06% / 40.67% |

The feature extractor and candidate search are shared, while calibration gains and Validation-selected KNN settings remain target-model-specific.

## Artifacts

- Merged raw inputs: `research/results/hotpotqa_v1/gemma31b/`
- Canonical read-only projection for existing routers: `results.jsonl`, `strategy_c/results.jsonl`, and `strategy_c/knn_integration/paired_ABC.jsonl`
- Raw-record recomputation audit: `research/results/hotpotqa_v1/gemma31b/merged_abc_validation.json`
- MiniLM output: `research/results/calibration/minilm_gemma31b/`
- T5 Direct and probability-KNN output: `research/results/calibration/t5_small_probability_gemma31b/`
- Transfer diagnostic: `research/results/calibration/cross_llm_gemma31b/`
- Offline artifact validation: `research/results/calibration/gemma31b_offline_validation.json`
- Updated tables: `research/paper/tables/table0_progress.tex`, `table4_main_results.tex`, and `table5_generalization.tex`

## Reproduction (no LLM inference)

```sh
.venv-pilot/bin/python -m research.experiments.calibration.prepare_gemma31b_cached_results
.venv-pilot/bin/python -m research.experiments.calibration.validate_gemma31b_merged_records
.venv-calibration/bin/python -m research.experiments.calibration.run_minilm_calibration --model gemma31b --reuse-shared-embeddings --latency-repeats 5
.venv-calibration/bin/python -m research.experiments.calibration.run_t5_probability_calibration --model gemma31b --mode evaluate --reuse-probabilities
.venv-calibration/bin/python -m research.experiments.calibration.evaluate_gemma31b_transfer
.venv-calibration/bin/python -m research.experiments.calibration.validate_gemma31b_offline_routing
.venv-calibration/bin/python -m unittest -v research.experiments.calibration.test_minilm_knn research.experiments.calibration.test_probability_knn
```

## Remaining work

The original Adaptive-RAG router, reverse 31B-to-12B transfer, priced-cost accounting, and a raw-output comparison with Tyler's independent C execution remain pending. No additional LLM experiment is required for the results reported here.
