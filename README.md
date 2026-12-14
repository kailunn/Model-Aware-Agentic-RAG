# Model-Aware Retrieval Gain Calibration

Course project repository for **Model-Aware Retrieval Gain Calibration with Frozen Question Representations**. The project compares fixed retrieval policies, a HotpotQA-only T5-Small direct router, and two KNN gain-regression variants:

- **MiniLM-KNN:** frozen 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` question vectors.
- **T5-KNN:** three normalized A/B/C candidate-label scores from the shared fine-tuned and frozen T5-Small classifier.

Both KNN methods use target-model-specific observed F1 gains from 50 Calibration questions. Validation-selected configurations are evaluated offline against response-free, per-question Gemma 12B and Gemma 31B outcome metrics on 150 held-out HotpotQA questions. The Streamlit app recomputes routing locally and displays saved metrics; generated Gemma answer text is omitted pending redistribution approval. It does not call Gemma, NRP, Elasticsearch, or any remote service.

## Repository map

```text
demo/                              cached-answer Streamlit demo and tests
adaptive-rag/                      licensed Adaptive-RAG source, prompts, BM25 server, metrics
research/experiments/calibration/  MiniLM/T5 KNN, validation, audit, and tests
research/experiments/pilot/        inference-safe A/B/C runners and compatibility adapter
research/experiments/splits/       frozen split verification/generation source
research/data/splits/hotpotqa_v1/  split metadata and question-only manifests
research/results/hotpotqa_v1/     answer-free A/B/C outcome metrics and summaries
research/results/calibration/     embeddings, probability features, gain memories, configs, predictions
research/figures/                  deterministic plot sources, numerical inputs, and rendered figures
research/reports/                  experiment reports and methodology report
```

`DATA_LICENSES.md` distinguishes project code, HotpotQA-derived artifacts, and model terms.

## Quick start: cached demo

Use Python 3.9 or later. From this directory:

```sh
python3 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r demo/requirements.txt
PYTHONPATH="$PWD" python -m streamlit run demo/app.py
```

The app supports the frozen 150 Test questions, Gemma 12B/31B, MiniLM-KNN, T5-KNN, T5 Direct, and fixed A/B/C policies. It uses the included question-only manifests, embeddings/probability vectors, calibration memories, selected configurations, and answer-free per-question outcome metrics. It computes routes and displays retrospective metrics when present. Cached answer text is not included in this public candidate, so it displays a clear unavailable message rather than inventing an answer. Other questions are rejected rather than substituted.

Run the demo tests:

```sh
PYTHONPATH="$PWD" python -m unittest discover -s demo/tests -v
```

## Reproduce the offline routing analysis

The compact source artifacts needed to inspect and re-run the offline KNN analyses are included. Install the recorded analysis environment, then run from the repository root:

```sh
python3 -m venv .venv-calibration
source .venv-calibration/bin/activate
python -m pip install -r research/experiments/calibration/requirements.txt
python -m unittest research.experiments.calibration.test_minilm_knn -v
python -m unittest research.experiments.calibration.test_probability_knn.ProbabilityKNNTests -v
```

The offline MiniLM tests include checks against the bundled frozen splits and answer-free outcome metrics. The probability-KNN core tests run without downloaded data. The additional silver-label provenance test in `test_probability_knn.py` requires the upstream archive described below; after downloading it, run `python -m unittest research.experiments.calibration.test_probability_knn -v`. Saved selected configurations and per-question router outputs are in `research/results/calibration/`. Recomputing score artifacts does not require generated answer text; independently rescoring those answers requires the private response artifacts and HotpotQA answer references.

The four generated-answer source files are intentionally absent from the public copy. If the project obtains redistribution approval, place authorized local copies at `research/results/hotpotqa_v1/gemma12b/results.jsonl`, `research/results/hotpotqa_v1/gemma12b/strategy_c/results.jsonl`, `research/results/hotpotqa_v1/gemma31b/results.jsonl`, and `research/results/hotpotqa_v1/gemma31b/strategy_c/results.jsonl`. These exact paths are Git-ignored. The app may then display the cached text; it still never performs live inference.

## Reproduce the T5-Small training

The fine-tuned checkpoint is intentionally not redistributed. The training script is `research/experiments/calibration/run_t5_probability_calibration.py`; its audit and epoch metrics are included. To reproduce training:

1. Obtain `data.tar.gz` from the original [Adaptive-RAG repository](https://github.com/starsuzi/Adaptive-RAG) and place it at `adaptive-rag/data.tar.gz`. The archived training run recorded SHA-256 `9c044a3977460040f9cf88128713718f036e551a9571bd4cd7df2861a28c0902`; verify it with `shasum -a 256 adaptive-rag/data.tar.gz` before use. The required records are `classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xxl/silver/{train,valid}.json` inside the archive.
2. Download `google-t5/t5-small` at revision `df1b051c49625cf57a3d0d8d3863ed4d13564fe4` into the Hugging Face cache configured as `.calibration-cache/huggingface`. No pretrained or fine-tuned checkpoint is redistributed.
3. Install the calibration dependencies and run:

   ```sh
   HF_HOME=.calibration-cache/huggingface \
     python -m research.experiments.calibration.run_t5_probability_calibration \
       --model gemma12b --mode train
   ```

This trains only the shared HotpotQA-only classifier. Target-model calibration uses the included response-free A/B/C F1/EM outcomes and does not fine-tune T5 again. The 79 classifier-validation records and the separate 25-question router-validation split serve different roles. The source archive remains external; verify its SHA-256 above and retain its upstream terms.

## Retrieval, scoring, and new inference

The original `adaptive-rag/` tree contains the BM25 retriever, Elasticsearch integration, A/B/C graph configurations, prompt templates, and answer metrics. For a new live run, the full external environment is required:

- Elasticsearch OSS 7.10.2 and the HotpotQA Wikipedia paragraph index used by the experiment (5,233,329 documents).
- The upstream HotpotQA Wikipedia corpus archive: `enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2`; the indexed corpus is not included.
- The evaluation-only HotpotQA source records for answer scoring. Only question text, IDs, and split metadata are redistributed here; obtain reference answers from the original dataset source and rebuild the evaluation projection locally.
- A compatible Python 3.9 runtime with dependencies from `research/config/pilot-runtime-py39.lock.txt` and upstream `adaptive-rag/requirements.txt`.
- Authorized NRP access and a locally supplied `NRP_API_KEY` in the environment for new Gemma generation. Never put credentials in this repository.

The submitted results are the completed experiments, not a guarantee that an external hosted API or institutionally managed index remains available. The relevant execution commands and settings are recorded in the E1 reports. New LLM inference is not needed to use the demo or inspect the included results.

## Rebuild figures

From the repository root, install `research/figures/requirements.txt` in the calibration environment. First generate the analysis CSV/SVG intermediates from the included manifests, response-free outcomes, and router artifacts; then build and validate the publication figures:

```sh
python -m research.experiments.calibration.analyze_adaptation_cost_and_transfer
python research/figures/scripts/build_all_figures.py
python research/figures/scripts/validate_figures.py
```

Input data and path-level provenance are in `research/figures/data/` and `research/figures/FIGURE_PROVENANCE.md`.

## Data, artifacts, and licensing

The frozen manifests in `research/data/splits/hotpotqa_v1/inference/` contain question text and identifiers only. They do not contain answer keys or supporting contexts. The included outcome records contain metrics and usage measurements but no generated Gemma answer text or API credentials. The fine-tuned T5 checkpoint, pretrained encoder weights, full HotpotQA corpus, Elasticsearch snapshot, original upstream dataset archives, and API credentials are not included.

The original Adaptive-RAG source and its Apache-2.0 license are preserved under `adaptive-rag/`. `LICENSE-PROPOSAL.md` records a proposed Apache-2.0 license for project-authored code, pending contributor approval. HotpotQA and other artifacts retain separate terms described in `DATA_LICENSES.md`; no one license in this repository is intended to cover them all.

## Known limits

- The interface is a cached research demonstration, not live retrieval or production QA.
- The experimental corpus and reference answers must be obtained separately for full inference/scoring reproduction.
- T5 candidate-label scores are normalized scores, not guaranteed calibrated probabilities.
- Cached per-question latency excludes fresh service startup, network conditions, and live feature/model loading.
- There are only 50 calibration and 25 router-validation questions; reported router comparisons should be interpreted with that sample size in mind.
