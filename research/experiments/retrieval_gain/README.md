# Retrieval Gain

- Experiment name: Retrieval Gain
- Research question: Do nearby original-classifier A/B/C probability vectors have similar target-LLM retrieval gains, and how do those gains differ across target LLMs?
- Related LaTeX table: T3
- Expected outputs: Per-model A/B/C probabilities, F1 scores, retrieval gains, probability-space diagnostics, and preferred strategies with split provenance.
- Status: Partial; Phase 0 gains, formal Gemma 12B A/B/C, and Gemma 12B MiniLM embedding-space KNN evaluation are complete, while original-classifier probabilities and Gemma 31B/model-router evaluations are pending
- Formal A/B source: `research/reports/E1_gemma12b_AB_full_inference.md` (50 calibration, 25 validation, 150 Test questions; 450/450 valid records)
- Formal C source: `research/reports/E1_gemma12b_C_full_inference.md` (50 calibration, 25 validation, 150 Test questions; 225/225 valid records)
- MiniLM calibration source: `research/reports/PHASE2_MINILM_CALIBRATION.md` (question-only embeddings; Validation-selected KNN; 150-question held-out Test)
