# Data, model, and upstream code terms

This file is a provenance summary, not legal advice. Each third-party component
retains its own terms; the proposed license for project-authored code does not
override them.

| Component | Included material | Source and terms |
|---|---|---|
| HotpotQA | Frozen question IDs/text and derived split metadata; no answer text | The [HotpotQA project](https://hotpotqa.github.io/) identifies the dataset and processed Wikipedia corpus as CC BY-SA 4.0. Preserve attribution and comply with share-alike terms for redistributed derivatives. Obtain the full dataset from the upstream source. |
| Adaptive-RAG | Selected upstream source, prompts, HotpotQA evaluation files | The original [`adaptive-rag/LICENSE`](adaptive-rag/LICENSE) is Apache License 2.0. Its copyright and notice files are preserved. The upstream data archive is not included. |
| T5-Small | No weights or checkpoint included | The [model card](https://huggingface.co/google-t5/t5-small) identifies Apache-2.0 licensing. Obtain weights from the official model repository and follow its terms. |
| MiniLM | No weights included; precomputed project question features are included | The [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) identifies Apache-2.0 licensing. Obtain weights from the official model repository and follow its terms. |
| Gemma inference | Answer-free outcome metrics only; generated answer text omitted | Permission to redistribute the cached Gemma response text has not been verified. The four answer-bearing result files remain private and are not included. Do not add them unless redistribution is authorized. |

The included question-derived artifacts remain subject to HotpotQA source terms.
No claim is made that a project-level license covers third-party data, model
weights, upstream code, or generated model outputs.
