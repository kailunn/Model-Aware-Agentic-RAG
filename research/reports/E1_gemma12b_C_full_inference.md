# E1 — Gemma 12B Strategy C Full HotpotQA Inference

**Final status: COMPLETE**

## A. Experiment Configuration

- Git branch: `suzyhuang`
- Git commit: `71fa19bcc2afa48b477f8e5eb9944482d9429041`
- Environment: `.venv-pilot`; Python 3.9.6
- Key dependencies: OpenAI 0.28.1; Elasticsearch client 7.9.1; Requests 2.32.3; Transformers 4.36.2; Jsonnet 0.21.0; spaCy 3.4.1
- Model: `gemma-small` → `google/gemma-4-12B-it-qat-w4a16-ct`
- Elasticsearch: OSS 7.10.2; `hotpotqa` index: 5,233,329 documents
- Configuration ID: `sha256:6b4a265d1857c7509000b2ae19345ee46835c895935d77bbd4528d4a0fc64803`
- Strategy: unchanged `ircot_qa_gpt_hotpotqa.jsonnet` IRCoT graph; BM25 depth 6; global paragraph cap 15; at most 10 reasoning/retrieval sentences
- Strategy-config SHA-256: `dff3e5d2f3eb006e49a8ccd27212e7dee212d75c1da19b17ad035519d2416165`
- Retriever-address-config SHA-256: `2f1c2c65ab1486e991d911b7d789fdc7f05b30018d6627f239071086062b845b`
- Reasoning/final-answer prompt: `gold_with_2_distractors_context_cot_qa_codex.txt` (SHA-256 `742a41797f13a2d1f5efe9bee0293367fe179521aaec19adbaeb69f897303ca6`)
- Decoding: max tokens 300; temperature 0; top-p 1; stop newline; thinking disabled
- Execution: sequential, calibration → validation → test, frozen manifest order

Frozen manifest SHA-256:

- `calibration.jsonl`: `d387583b768319c91edb832502cfa78349a4957e6596c433b51d8c6179d59d9f`
- `inference/calibration.jsonl`: `0917e208cdaea7a429e3f922a12557c93982ccf1b1a1ab83f89df3ae67e9f585`
- `validation.jsonl`: `738d6508d57dae28179c039ae7611111ec27c01859ead046104bd7cad09b72d0`
- `inference/validation.jsonl`: `bcffb56de3a6b15eb0b138c0c007ce320334b0c1749c634e293058f1e8f5bbe1`
- `test.jsonl`: `be530a7228aa8e0964ed70b56d4752f20d63f93ad30f0db769ca7726fdc0d4c2`
- `inference/test.jsonl`: `39383a6c70643e2465a65eea19e96714c0695f5a0fe9e7d18e7a1262ddc12c1f`
- `split_metadata.json`: `725ff6f37647cb511897395ce9420f2738bb872201109e165f5065a6a38ee6f6`

Exact command:

```sh
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --execute
```

## B. Completion Summary

| Split | Expected | Completed | Failed | Missing |
|---|---:|---:|---:|---:|
| Calibration | 50 | 50 | 0 | 0 |
| Validation | 25 | 25 | 0 | 0 |
| Test | 150 | 150 | 0 | 0 |
| **Total** | **225** | **225** | **0** | **0** |

## C. Per-Split Results

| Split | N | Completed | Mean F1 | Mean EM | Mean Latency (s) | Mean Retrieval Calls | Mean Retrieval Iterations | Mean LLM Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Calibration | 50 | 50 | 0.4148 | 0.3400 | 18.1469 | 9.8400 | 9.8400 | 10.8400 |
| Validation | 25 | 25 | 0.4872 | 0.4000 | 17.2461 | 10.0000 | 10.0000 | 11.0000 |
| Test | 150 | 150 | 0.3909 | 0.2800 | 17.8654 | 9.4867 | 9.4867 | 10.4867 |

## D. Official Held-out Test Results — Gemma 12B / Strategy C (n = 150)

The following values are official held-out results computed exclusively over the 150 frozen Test questions.

- Mean F1: 0.3909
- Mean EM: 0.2800
- Mean latency: 17.8654 seconds
- Mean retrieval calls / iterations: 9.4867
- Mean LLM API calls: 10.4867
- Total LLM API calls: 1573
- Reported input/output/total tokens: 4778116 / 50442 / 4828558

## E. Resource Usage

- Full 225-question experiment LLM API calls: 2390
- Full experiment retrieval calls / iterations: 2165
- Full experiment input/output/total tokens: 7261146 / 77723 / 7338869
- Full experiment recorded latency: 4018.3151 seconds
- Retries / failed attempts: 1 / 0
- Monetary cost is not estimated because no verified pricing policy is recorded.

## F. Data Integrity

- Frozen 50/25/150 split projection and 225 unique IDs: PASS
- Zero overlap with Phase 0: PASS
- Missing / unexpected / duplicate / invalid records: 0 / 0 / 0 / 0
- Independent post-run audit: PASS (225 unique records in exact manifest order; all EM/F1 values reproduced from saved answers).
- Model and strategy identity, per-call retrieval traces, HotpotQA corpus identity, IRCoT call relationships, and metric ranges: PASS.
- Inference-safe inputs contain no answers, contexts, supporting facts, oracle labels, or evaluation scores; gold is opened only after generation.
- A/B/C question-ID alignment on all three splits, including exactly 150 identical Test IDs: PASS; A/B inference was not rerun.

## G. Artifacts

- `research/results/hotpotqa_v1/gemma12b/strategy_c/results.jsonl` — per-question inference and evaluation records
- `research/results/hotpotqa_v1/gemma12b/strategy_c/traces/` — LLM and retrieval traces
- `research/results/hotpotqa_v1/gemma12b/strategy_c/chains/` — raw reasoning chains
- `research/results/hotpotqa_v1/gemma12b/strategy_c/checkpoint.json` — atomic resume checkpoint
- `research/results/hotpotqa_v1/gemma12b/strategy_c/summary_metrics.json` — split and overall aggregates
- `research/results/hotpotqa_v1/gemma12b/strategy_c/knn_integration/calibration_ABC.jsonl` — calibration-only A/B/C gains
- `research/results/hotpotqa_v1/gemma12b/strategy_c/knn_integration/paired_ABC.jsonl` — aligned split-aware A/B/C scores and gains
- `research/paper/tables/table0_progress.tex` and `research/paper/tables/table4_main_results.tex` — paper table sources
- `research/paper/main.pdf` — rebuilt paper

## H. Reproduction and Resume

```sh
.venv-pilot/bin/python -m uvicorn serve:app --host 127.0.0.1 --port 8000 --app-dir adaptive-rag/retriever_server
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --execute
.venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --validate
```

The execute command is also the resume command: compatible validated records are skipped. The validate command recomputes aggregates without API requests.

## I. Final Status

**COMPLETE:** All 225 Strategy C records completed and validated; all 150 Test records are present and official Test metrics were computed.
