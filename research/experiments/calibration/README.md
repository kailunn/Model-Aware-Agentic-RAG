# MiniLM retrieval-gain calibration

This module implements frozen question embeddings plus deterministic KNN
regression over model-specific observed A/B/C answer-F1 gains. It performs no
neural fine-tuning and makes no LLM inference calls.

The formal Gemma 12B run uses 50 frozen Calibration questions as memory, 25
Validation questions for selecting `K` and weighting, and 150 held-out Test
questions for one final offline evaluation. Question embeddings are reusable;
gain memories remain target-model specific.

Run the tests and experiment from the repository root:

```sh
HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-calibration/bin/python -m unittest \
  research.experiments.calibration.test_minilm_knn -v

HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-calibration/bin/python -m \
  research.experiments.calibration.run_minilm_calibration --model gemma12b
```

`--model gemma31b` uses the same code and shared embeddings with a separate
model-specific memory/output directory. The merged 31B exports require one
deterministic schema projection before evaluation:

```sh
.venv-pilot/bin/python -m \
  research.experiments.calibration.prepare_gemma31b_cached_results

.venv-calibration/bin/python -m \
  research.experiments.calibration.run_minilm_calibration \
  --model gemma31b --reuse-shared-embeddings
```

## HotpotQA-only T5-Small probability-space calibration

The T5 pipeline extracts the official release's FLAN-T5-XXL-derived HotpotQA
silver labels directly from `adaptive-rag/data.tar.gz`, removes every frozen
ID and normalized question-text match, and creates a fixed 313/79 classifier
train/validation split. The frozen router Validation split is never used for
classifier training or checkpoint selection.

```sh
HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-calibration/bin/python -m unittest \
  research.experiments.calibration.test_probability_knn -v

HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-calibration/bin/python -m \
  research.experiments.calibration.run_t5_probability_calibration --mode all
```

The model cache and selected checkpoint live under ignored
`.calibration-cache/` paths. `--mode evaluate` recomputes probabilities and
offline metrics from the selected local checkpoint without training or NRP
inference.

For Gemma 31B, reuse the already frozen probability features without model
execution or retraining:

```sh
.venv-calibration/bin/python -m \
  research.experiments.calibration.run_t5_probability_calibration \
  --model gemma31b --mode evaluate --reuse-probabilities
```

