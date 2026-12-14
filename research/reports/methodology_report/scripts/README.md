# Plotting scripts

No external plotting script is required. The training curves are rendered
directly and reproducibly by PGFPlots in
`../figures/training_diagnostics.tex`, using the eight epoch records from:

`research/results/calibration/t5_small_probability_gemma12b/training_metrics.json`

Keeping the values in the figure source avoids a generated raster asset and
makes the published points reviewable in version control.
