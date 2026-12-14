# Standalone methodology report

This directory builds the standalone report **Model-Aware Agentic RAG:
Training-Free Retrieval Routing Across LLMs**. It is independent of the
tables-only document under `research/paper/`.

## Build

From this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

To remove only LaTeX-generated intermediates while preserving `main.pdf`:

```sh
latexmk -c main.tex
```

The build uses BibTeX through `natbib`; `latexmk` runs the necessary passes.
The three figures are native TikZ/PGFPlots sources under `figures/`.

## Verified data sources

- `research/results/calibration/t5_small_probability_gemma12b/silver_data_audit.json`
- `research/results/calibration/t5_small_probability_gemma12b/training_metrics.json`
- `research/results/calibration/t5_small_probability_gemma12b/classifier_split_ids.json`
- `research/data/splits/hotpotqa_v1/split_metadata.json`
- `research/experiments/calibration/run_t5_probability_calibration.py`
- `research/experiments/calibration/probability_knn.py`
- `research/reports/E1_gemma12b_AB_full_inference.md`
- `research/reports/E1_gemma12b_C_full_inference.md`

No LLM inference or model training is required to reproduce the report. Figure
2 embeds the epoch values from the immutable training log directly in its
PGFPlots source.
