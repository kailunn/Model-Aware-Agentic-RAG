#!/usr/bin/env python3
"""Run the fixed two-question LenckCuak Adaptive-RAG classifier pilot.

This script performs classifier-only inference. It does not call a retriever,
an answering LLM, or any paid API. The checkpoint is manually gated, so the
operator must first be granted access and authenticate with Hugging Face.
"""

import argparse
import json
import math
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


MODEL_ID = "LenckCuak/Adaptive-RAG"
MODEL_REVISION = "70cd2f9fa345f308923f898bb28686f5f540a2bc"
MODEL_SUBFOLDER = "classifier/t5-large"
EXPECTED_IDS = ["5a737e4655429908901be2cc", "5a746a4455429974ef308bf6"]
CANDIDATES = ("A", "B", "C")
DOCUMENTED_PREFIX = "Classify the complexity of the following query: "


def parse_args():
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo / "research/data/splits/hotpotqa_v1/inference/calibration.jsonl",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument(
        "--input-format",
        choices=("documented_prompt", "raw_question"),
        default="documented_prompt",
        help="The model card documents a prefixed prompt; upstream training used raw questions.",
    )
    parser.add_argument("--validate-input-only", action="store_true")
    return parser.parse_args(), repo


def load_two_questions(manifest):
    rows = []
    with manifest.open(encoding="utf-8") as handle:
        for _ in range(2):
            rows.append(json.loads(next(handle)))
    observed = [row["question_id"] for row in rows]
    if observed != EXPECTED_IDS:
        raise ValueError("pilot IDs changed: expected %r, observed %r" % (EXPECTED_IDS, observed))
    for row in rows:
        if set(row).intersection({"answer", "answers_objects", "contexts"}):
            raise ValueError("inference input unexpectedly contains answer or gold-context fields")
    return rows


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def format_input(question, input_format):
    if input_format == "documented_prompt":
        return DOCUMENTED_PREFIX + question
    return question


def score_candidates(model, tokenizer, encoded_input, device, torch):
    scores = {}
    target_tokens = {}
    with torch.inference_mode():
        for label in CANDIDATES:
            target = tokenizer(text_target=label, return_tensors="pt", add_special_tokens=True)
            labels = target["input_ids"].to(device)
            mask = labels.ne(tokenizer.pad_token_id)
            if not mask.any():
                raise ValueError("candidate %s has no scoreable tokens" % label)
            output = model(**encoded_input, labels=labels)
            token_log_probs = torch.log_softmax(output.logits, dim=-1)
            selected = token_log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            score = selected.masked_select(mask).sum()
            scores[label] = float(score.detach().cpu())
            target_tokens[label] = {
                "token_ids_including_eos": labels[0].detach().cpu().tolist(),
                "tokens_including_eos": tokenizer.convert_ids_to_tokens(labels[0].detach().cpu().tolist()),
                "decoded_skip_special_tokens": tokenizer.decode(
                    labels[0].detach().cpu(), skip_special_tokens=True
                ).strip(),
                "scoreable_token_count": int(mask.sum().detach().cpu()),
            }

    tensor = torch.tensor([scores[label] for label in CANDIDATES], dtype=torch.float64)
    probabilities = torch.softmax(tensor, dim=0).tolist()
    return scores, dict(zip(CANDIDATES, probabilities)), target_tokens


def infer_once(model, tokenizer, question, input_format, device, torch):
    formatted = format_input(question, input_format)
    encoded = tokenizer(formatted, return_tensors="pt", max_length=384, truncation=True)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            num_beams=1,
            max_new_tokens=4,
        )
    raw_generated = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    generated_class = raw_generated if raw_generated in CANDIDATES else None
    scores, probabilities, target_tokens = score_candidates(
        model, tokenizer, encoded, device, torch
    )
    elapsed = time.perf_counter() - start
    maximum_likelihood_class = max(CANDIDATES, key=probabilities.get)
    return {
        "formatted_input": formatted,
        "raw_generated_output": raw_generated,
        "generated_class": generated_class,
        "maximum_likelihood_candidate_class": maximum_likelihood_class,
        "log_score_A": scores["A"],
        "log_score_B": scores["B"],
        "log_score_C": scores["C"],
        "P_A": probabilities["A"],
        "P_B": probabilities["B"],
        "P_C": probabilities["C"],
        "candidate_target_tokens": target_tokens,
        "inference_seconds": elapsed,
    }


def validate_result(primary, repeated):
    log_scores = [primary["log_score_" + label] for label in CANDIDATES]
    probabilities = [primary["P_" + label] for label in CANDIDATES]
    checks = {
        "finite_log_scores": all(math.isfinite(value) for value in log_scores),
        "finite_probabilities": all(math.isfinite(value) for value in probabilities),
        "probabilities_in_unit_interval": all(0.0 <= value <= 1.0 for value in probabilities),
        "probabilities_sum_to_one": math.isclose(sum(probabilities), 1.0, abs_tol=1e-9),
        "candidate_labels_round_trip": all(
            primary["candidate_target_tokens"][label]["decoded_skip_special_tokens"] == label
            for label in CANDIDATES
        ),
        "generated_label_valid": primary["generated_class"] in CANDIDATES,
        "generated_matches_ml_candidate": primary["generated_class"]
        == primary["maximum_likelihood_candidate_class"],
        "repeat_generated_output_identical": primary["raw_generated_output"]
        == repeated["raw_generated_output"],
        "repeat_scores_close": all(
            math.isclose(primary["log_score_" + label], repeated["log_score_" + label], abs_tol=1e-6)
            for label in CANDIDATES
        ),
    }
    required = [key for key in checks if key != "generated_matches_ml_candidate"]
    return checks, "PASS" if all(checks[key] for key in required) else "FAIL"


def main():
    args, repo = parse_args()
    rows = load_two_questions(args.manifest)
    if args.validate_input_only:
        print(json.dumps({"status": "input_valid", "questions": rows}, indent=2))
        return 0
    if args.output_dir is None:
        raise SystemExit("--output-dir is required for inference")

    try:
        import torch
        import transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("install the isolated pilot dependencies first: %s" % exc)

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, subfolder=MODEL_SUBFOLDER
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, subfolder=MODEL_SUBFOLDER
    )
    model.to(args.device)
    model.eval()
    load_seconds = time.perf_counter() - load_start

    results = []
    for row in rows:
        primary = infer_once(
            model, tokenizer, row["question_text"], args.input_format, args.device, torch
        )
        repeated = infer_once(
            model, tokenizer, row["question_text"], args.input_format, args.device, torch
        )
        checks, status = validate_result(primary, repeated)
        primary.update(
            {
                "question_id": row["question_id"],
                "question_text": row["question_text"],
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "execution_device": args.device,
                "probability_definition": "candidate-normalized sequence probabilities",
                "validation_checks": checks,
                "validation_status": status,
                "repeat_inference_seconds": repeated["inference_seconds"],
            }
        )
        results.append(primary)

    artifact = {
        "status": "completed" if all(row["validation_status"] == "PASS" for row in results) else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_subfolder": MODEL_SUBFOLDER,
        "input_format": args.input_format,
        "manifest": str(args.manifest.relative_to(repo)),
        "load_seconds": load_seconds,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "mps_available": torch.backends.mps.is_available(),
        },
        "results": results,
    }
    output = args.output_dir / "results.json"
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

