# Figure Provenance

All figures in this directory are generated deterministically from repository evidence. No generative-image model, screenshot, Word table, or manually transcribed manuscript value is used as a numerical source.

## Global validation and conventions

- Frozen protocol: 50 Calibration, 25 Router Validation, and 150 held-out Test questions.
- Formal metrics use only the 150 Test IDs in `research/data/splits/hotpotqa_v1/inference/test.jsonl`.
- Calibration costs use only the 50 IDs in the inference-safe Calibration manifest and all three cached strategies.
- KNN and Direct Router rows are aggregated from per-question prediction JSONL files, not paper tables.
- Answer F1 is the arithmetic mean of the existing per-question HotpotQA F1 values. EM, retrieval calls, LLM calls, tokens, and cached latency are aggregated analogously.
- Figure 4 uncertainty bars are deterministic percentile bootstrap intervals for each method's mean F1: 2,000 question-level resamples, seed 4812026. They are not pairwise significance tests.
- SVG files contain native vector geometry and text. PDFs are vector exports. PNGs are rendered at 400 DPI.
- `data/source_artifact_hashes.json` records SHA-256 checksums for every numerical source consumed by the build; `data/figure_validation.json` records output-format checks.

## Figure 1 — Model-Aware Retrieval Gain Calibration

**Purpose.** Show the implemented separation among shared frozen representation preparation, offline target-model calibration, and online routing.

**Implementation evidence.**

- `research/experiments/calibration/minilm_knn.py`
- `research/experiments/calibration/probability_knn.py`
- `research/experiments/calibration/run_minilm_calibration.py`
- `research/experiments/calibration/run_t5_probability_calibration.py`
- model-specific `calibration_memory.jsonl` and `selected_config.json` files under `research/results/calibration/`

**Transformation.** `plot_method_architecture.py` encodes the verified algorithm: question-only frozen features; `G_A=0`, `G_B=F1_B−F1_A`, `G_C=F1_C−F1_A`; target-specific 50-question memories; KNN regression; and deterministic A→B→C cost-preferred ties. Gold references appear only in offline answer scoring. They do not enter the online path.

**Auxiliary data.** `data/figure1_architecture_config.json` records the components and code sources represented.

**Outputs.** `figure1_method_architecture.{svg,pdf,png}`.

## Figure 2 — Dataset Construction and Leakage Prevention

**Purpose.** Distinguish classifier preparation from the frozen routing protocol and demonstrate the exclusion boundary.

**Original inputs.**

- When separately obtained: `adaptive-rag/data.tar.gz`, specifically `classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xxl/silver/{train,valid}.json`.
- `research/data/splits/hotpotqa_v1/inference/{calibration,validation,test}.jsonl`
- `research/results/calibration/t5_small_probability_gemma12b/classifier_split_ids.json`
- `research/results/calibration/t5_small_probability_gemma12b/silver_data_audit.json`

**Transformation and checks.** The script validates the bundled `silver_data_audit.json`, split-ID partition, manifest counts, and the saved source-archive SHA-256 audit. If `adaptive-rag/data.tar.gz` is present, it additionally reads the archive, filters `dataset_name == "hotpotqa"`, checks 515 unique released examples, excludes ID or normalized-question overlap with all frozen 225 questions, verifies 123 exclusions and 392 eligible examples, and checks that saved 313/79 IDs partition the eligible IDs. Without the archive (the public default), `source_records_reconstructed` is false and the figure is explicitly based on the preserved audit rather than a fresh source-record reconstruction.

**Derived data.** `data/dataset_counts.csv` and `data/dataset_count_verification.json`.

**Outputs.** `figure2_dataset_partition.{svg,pdf,png}`.

## Figure 3 — T5-Small Training Diagnostics

**Purpose.** Show actual classifier fine-tuning and classifier-validation history.

**Original input.** `research/results/calibration/t5_small_probability_gemma12b/training_metrics.json`.

**Transformation and checks.** `plot_training_diagnostics.py` extracts the eight recorded epoch means without smoothing or interpolation. It verifies epoch 8 as the selected checkpoint, validation accuracy 0.5696202532, and macro-F1 0.5574186992. These are classifier-label metrics on 79 examples, not QA answer metrics.

**Derived data.** `data/training_history.csv`.

**Outputs.** `figure3_training_diagnostics.{svg,pdf,png}`.

## Figure 4A/B — Quality versus Retrieval Cost

**Purpose.** Compare formal Test answer quality with cached strategy latency and retrieval effort.

**Original inputs.**

- Frozen Test manifest above.
- Gemma 12B A/B: `research/results/hotpotqa_v1/gemma12b/outcome_metrics.jsonl`.
- Gemma 12B C: `research/results/hotpotqa_v1/gemma12b/strategy_c/outcome_metrics.jsonl`.
- Gemma 31B A/B: `research/results/hotpotqa_v1/gemma31b/outcome_metrics.jsonl`.
- Gemma 31B C: `research/results/hotpotqa_v1/gemma31b/strategy_c/outcome_metrics.jsonl`.
- Direct Router: `research/results/calibration/t5_small_probability_gemma{12b,31b}/direct_test_predictions.jsonl`.
- MiniLM-KNN: `research/results/calibration/minilm_gemma{12b,31b}/test_predictions.jsonl`.
- T5-KNN: `research/results/calibration/t5_small_probability_gemma{12b,31b}/test_predictions.jsonl`.

**Transformation and checks.** Every method must have exactly the same 150 Test IDs. Means are recomputed from per-question values. The script then compares F1, EM, calls, token, and latency means at 1e-12 absolute tolerance against `research/results/analysis/adaptation_cost_and_transfer/online_method_costs.csv`; disagreement aborts the build.

**Metric caveat.** Cached latency is the recorded latency of the selected previously executed strategy. It excludes live deployment, UI, and most routing overhead and is not wall-clock throughput.

**Derived data.** `data/model_test_summary.csv`, including individual-method mean-F1 bootstrap intervals.

**Outputs.** `figure4a_f1_vs_latency.{svg,pdf,png}` and `figure4b_f1_vs_retrieval.{svg,pdf,png}`.

## Figure 5 — Calibration Cost and Break-Even

**Purpose.** Project when reduced online latency relative to Always C recovers the one-time model-specific calibration latency.

**Original inputs.**

- The raw Gemma A/B/C files listed for Figure 4, filtered to the 50 Calibration IDs.
- Test prediction files listed for Figure 4.
- Router timing measurements in `research/results/calibration/minilm_gemma{12b,31b}/test_summary_metrics.json` and `research/results/calibration/t5_small_probability_gemma{12b,31b}/test_summary_metrics.json`.

**Formulas.**

`C_cal = sum over 50 calibration questions and A/B/C of recorded latency`.

`C_adaptive(N) = C_cal + N × (mean cached selected-strategy latency + measured local router overhead)`.

`C_AlwaysC(N) = N × mean cached Always-C latency`.

For a positive denominator, `N_BE = ceil(C_cal / (C_AlwaysC − C_router − C_selected))`; otherwise there is no finite break-even.

**Checks.** Recomputed latency-equivalent break-even counts must be 214 and 671 for Gemma 12B MiniLM/T5-KNN and 1,280 and 232 for Gemma 31B MiniLM/T5-KNN. These are cost projections, not observed runs on additional questions. Summed per-question latency is not measured wall-clock runtime. Shared encoder preparation and initial T5 fine-tuning are excluded; local per-question representation/KNN overhead is included.

**Derived data.** `data/calibration_costs.csv`, `data/break_even_results.csv`, and `data/break_even_curves.csv`.

**Outputs.** `figure5_break_even.{svg,pdf,png}`.

## Regeneration

Run the commands in `README.md` in order: cost/transfer analysis, figure build, then figure validation. The sequence is:

```bash
python -m research.experiments.calibration.analyze_adaptation_cost_and_transfer
python research/figures/scripts/build_all_figures.py
python research/figures/scripts/validate_figures.py
```

using an environment that satisfies `research/figures/requirements.txt`.

