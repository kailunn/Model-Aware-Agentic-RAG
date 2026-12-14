# Reproducible Research Figures

This directory contains deterministic, data-backed generation code for the five numbered figures in the research-paper draft. Figure 4 has two separate outputs (4A and 4B) for readability.

## Regenerate everything

From the repository root:

```bash
python3 -m venv /tmp/model-aware-figures-venv
/tmp/model-aware-figures-venv/bin/python -m pip install -r research/figures/requirements.txt
/tmp/model-aware-figures-venv/bin/python -m research.experiments.calibration.analyze_adaptation_cost_and_transfer
/tmp/model-aware-figures-venv/bin/python research/figures/scripts/build_all_figures.py
/tmp/model-aware-figures-venv/bin/python research/figures/scripts/validate_figures.py
```

The cost/transfer analysis creates CSV/SVG intermediates used by the figure builder. The sequence is offline after dependencies are installed. It validates frozen IDs and counts, recomputes aggregates, and writes:

- editable SVG to `research/figures/svg/`
- vector PDF to `research/figures/pdf/`
- 400-DPI PNG to `research/figures/png/`
- derived, traceable CSV/JSON to `research/figures/data/`

The scripts fail rather than plotting if dataset counts, Test alignment, validated means, or break-even values disagree. The public copy omits the upstream Adaptive-RAG silver-label archive; Figure 2 uses the bundled, previously validated audit and checksum. If the archive is obtained separately, the verifier also reconstructs the silver-label counts from source records.

## Figure mapping

| Manuscript figure | Regenerated source |
|---|---|
| Method architecture | `figure1_method_architecture` |
| Dataset partitioning and leakage prevention | `figure2_dataset_partition` |
| T5-Small training diagnostics | `figure3_training_diagnostics` |
| F1 versus cached latency | `figure4a_f1_vs_latency` |
| F1 versus retrieval calls | `figure4b_f1_vs_retrieval` |
| Calibration cost and break-even | `figure5_break_even` |

No current manuscript file is modified by this pipeline. Integration should be performed separately after confirming that the manuscript captions preserve the limitations documented in `FIGURE_PROVENANCE.md`.

