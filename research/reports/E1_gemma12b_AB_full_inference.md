# E1 — Gemma 12B A/B Full HotpotQA Inference

**Final status: COMPLETE**

## A. Experiment Setup

- Git branch: `suzyhuang`
- Git commit: `71fa19bcc2afa48b477f8e5eb9944482d9429041`
- Environment: `.venv-pilot`; Python 3.9.6
- Model alias: `gemma-small`
- Resolved model ID: `google/gemma-4-12B-it-qat-w4a16-ct`
- Elasticsearch: OSS 7.10.2; `hotpotqa` index: 5,233,329 documents
- Dataset version: `hotpotqa_v1`
- Configuration ID: `sha256:eb18135d27f1931cdce006764e46919d1e24d803cc3a1fdc8b2155217ed03ca4`
- Prompt/decoding: unchanged Phase 0 Adaptive-RAG prompts; max tokens 300; temperature 0; top-p 1; stop `\n`; thinking disabled
- Retrieval: unchanged single-step `oner_qa_gpt_hotpotqa.jsonnet`, HotpotQA corpus, five-hit upstream retriever
- Execution: sequential (concurrency 1), calibration → validation → test, manifest order, A then B per question

Frozen manifest SHA-256:

- `calibration.jsonl`: `d387583b768319c91edb832502cfa78349a4957e6596c433b51d8c6179d59d9f`
- `inference/calibration.jsonl`: `0917e208cdaea7a429e3f922a12557c93982ccf1b1a1ab83f89df3ae67e9f585`
- `validation.jsonl`: `738d6508d57dae28179c039ae7611111ec27c01859ead046104bd7cad09b72d0`
- `inference/validation.jsonl`: `bcffb56de3a6b15eb0b138c0c007ce320334b0c1749c634e293058f1e8f5bbe1`
- `test.jsonl`: `be530a7228aa8e0964ed70b56d4752f20d63f93ad30f0db769ca7726fdc0d4c2`
- `inference/test.jsonl`: `39383a6c70643e2465a65eea19e96714c0695f5a0fe9e7d18e7a1262ddc12c1f`
- `split_metadata.json`: `725ff6f37647cb511897395ce9420f2738bb872201109e165f5065a6a38ee6f6`

Exact execution command:

```sh
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --execute
```

## B. Completion Summary

| Split | Strategy | Completed | Failed attempts | Missing | Expected |
|---|---:|---:|---:|---:|---:|
| calibration | A | 50 | 0 | 0 | 50 |
| calibration | B | 50 | 0 | 0 | 50 |
| validation | A | 25 | 0 | 0 | 25 |
| validation | B | 25 | 0 | 0 | 25 |
| test | A | 150 | 0 | 0 | 150 |
| test | B | 150 | 0 | 0 | 150 |

## C. Main Results

| Split | Strategy | Completed / Expected | Mean F1 | Mean EM | Mean Latency (s) | Mean Retrieval Calls |
|---|---:|---:|---:|---:|---:|---:|
| calibration | A | 50 / 50 | 0.2024 | 0.1400 | 2.3843 | 0.0000 |
| calibration | B | 50 / 50 | 0.3082 | 0.2400 | 1.9177 | 1.0000 |
| validation | A | 25 / 25 | 0.3600 | 0.2800 | 1.9035 | 0.0000 |
| validation | B | 25 / 25 | 0.3940 | 0.3200 | 2.2247 | 1.0000 |
| test | A | 150 / 150 | 0.2393 | 0.1667 | 1.7295 | 0.0000 |
| test | B | 150 / 150 | 0.3281 | 0.2467 | 1.8792 | 1.0000 |

## D. Resource Usage

- Total LLM API calls: 450
- Total reported input tokens: 1027611
- Total reported output tokens: 24619
- Total reported tokens: 1052230
- Total end-to-end inference latency: 859.607 seconds
- Retry count: 0
- Failed attempts: 0

## E. Data Integrity

- Manifest consistency and exact question projection: PASS
- 225 unique IDs and zero Phase 0 overlap: PASS
- Duplicate successful records: 0
- Missing successful records: 0
- Invalid successful records: 0
- Evaluation consistency: upstream DROP EM/F1 utility; gold opened only after generation
- Prompt leakage: inference-safe reader rejects answers, contexts, supporting facts, oracle labels, and per-question F1
- Strategy A retrieval calls: required zero; Strategy B: original single-step graph and trace
- Phase 0 outputs were read-only and not overwritten

## F. Output Files

- `results.jsonl` — machine-readable validated predictions
- `attempts.jsonl` — failed/incomplete attempts, when present
- `traces/*_llm.jsonl` — sanitized API accounting
- `traces/*_retrieval.jsonl` — retrieval requests, document IDs, and responses
- `checkpoint.json` — atomic resume checkpoint
- `execution_log.jsonl` — incremental execution log
- `summary_metrics.json` — aggregate validation and resource metrics
- `knn_integration/calibration_AB.jsonl` — calibration-only A/B gain integration rows

## G. Reproduction

Start the existing retriever if it is not already running:

```sh
.venv-pilot/bin/python -m uvicorn serve:app --port 8000 --app-dir adaptive-rag/retriever_server
```

Reproduce or resume (already-completed valid records are skipped):

```sh
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --execute
```

Validate and regenerate the report without inference:

```sh
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --validate
```

## H. Final Status

**COMPLETE:** All 450 required records completed and validated.
