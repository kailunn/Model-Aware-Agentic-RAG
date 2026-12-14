# Model-Aware RAG Streamlit Demo

This lightweight presentation app accepts pasted question text and executes the project's frozen routing logic on the 150-question HotpotQA Test split. It supports:

- Embedding-Space Gain Calibration (MiniLM-KNN)
- Probability-Space Gain Calibration (T5-KNN)
- Fine-tuned T5-Small Direct Router
- Always-A, Always-B, and Always-C reference policies
- Gemma 12B and Gemma 31B, including a side-by-side view

The KNN routes are recomputed from precomputed question features, the selected target model's 50-question calibration memory, and the validation-selected configuration. Saved routing predictions are validation references only. This public copy contains response-free outcome metrics, but omits generated Gemma answer text pending redistribution approval. The app shows a clear notice and still displays the computed route and recorded metrics; it never fabricates an answer or calls an LLM, Elasticsearch, NRP, or any network service.

Paste a frozen Test question into **Ask a Question**, choose the target model and routing method, then click **Run Question**. Matching ignores leading, trailing, and repeated whitespace (and letter case) but does not use fuzzy search or substitute another question. Two sidebar shortcuts load the recording examples without running them automatically.

## Required artifacts

The repository must contain:

- `research/data/splits/hotpotqa_v1/inference/{calibration,test}.jsonl`
- `research/results/calibration/minilm_hotpotqa_v1/`
- `research/results/calibration/minilm_gemma{12b,31b}/`
- `research/results/calibration/t5_small_probability_gemma{12b,31b}/`
- `research/results/hotpotqa_v1/gemma{12b,31b}/`

The A/B and Strategy C folders contain `outcome_metrics.jsonl` files with IDs, split, F1/EM, calls, tokens, and latency, but no answer strings. The app fails visibly if routing features or metrics are malformed; missing cached answers are handled gracefully. If redistribution approval is obtained, put authorized local answer records at the corresponding ignored `results.jsonl` paths documented in the root README. Do not commit those files before approval.

## Install and launch

From the repository root, create an isolated environment if desired:

```bash
python3 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r demo/requirements.txt
PYTHONPATH="$PWD" python -m streamlit run demo/app.py
```

Run the backend validation suite with:

```bash
python -m unittest discover -s demo/tests -v
```

## Leakage boundary

Only inference-safe question text and frozen features enter the online route. KNN memory contains exactly the 50 Calibration questions. The 25 Router Validation questions selected hyperparameters beforehand and are not added to memory. Test F1, EM, gold answers, and oracle strategies are not read during route selection. An optional post-route panel may display the selected cached answer's retrospective F1/EM for education.

## Known limitations

- This is cached replay, not a live RAG system or production latency benchmark.
- Generated Gemma answer text is not bundled in this public candidate; the UI displays route and available metrics only.
- Question selection is restricted to the frozen 150-question Test set because features are precomputed.
- T5 candidate-label scores are normalized scores, not guaranteed calibrated probabilities.
- Cached latency excludes Streamlit rendering and does not equal live end-to-end deployment latency.
- Calibration examples display question text and observed gains for explanation, but never gold answers.
