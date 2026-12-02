#!/usr/bin/env python3
"""Evaluate the isolated hand-authored multidomain L2 stress run."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage3_l2_multidomain"
EVIDENCE_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage3_l2_multidomain"
PREDICTION_PATH = EVIDENCE_DIR / "runs" / "stress-01" / "predictions.jsonl"
SUMMARY_PATH = EVIDENCE_DIR / "verification.json"
BOUNDARY_PATH = EVIDENCE_DIR / "boundary_samples.jsonl"
DOMAINS = ("math", "code", "text")


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_matrix(sample_ids, predictions, truth, decision_key):
    tp = fp = tn = fn = hard_fp = hard_total = 0
    errors = []
    for sample_id in sample_ids:
        label = truth[sample_id]
        prediction = predictions[sample_id]
        if decision_key == "ngram":
            flagged = bool(prediction["ngram"]["flagged"])
        else:
            flagged = bool(prediction[decision_key])
        positive = bool(label["is_contaminated"])
        if positive and flagged:
            tp += 1
        elif positive:
            fn += 1
            errors.append({"sample_id": sample_id, "error": "false_negative", "category": label["category"]})
        elif flagged:
            fp += 1
            errors.append({"sample_id": sample_id, "error": "false_positive", "category": label["category"]})
        else:
            tn += 1
        if label["is_hard_negative"]:
            hard_total += 1
            hard_fp += int(flagged)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "hard_negative_fpr": hard_fp / hard_total if hard_total else None,
        "errors": errors,
    }


def main():
    truth_rows = read_jsonl(DATA_DIR / "truth.jsonl")
    input_rows = read_jsonl(DATA_DIR / "blind_input.jsonl")
    benchmark_rows = read_jsonl(DATA_DIR / "benchmarks" / "synthetic_eval.jsonl")
    prediction_rows = read_jsonl(PREDICTION_PATH)
    truth = {item["sample_id"]: item for item in truth_rows}
    inputs = {item["sample_id"]: item for item in input_rows}
    benchmarks = {item["benchmark_id"]: item for item in benchmark_rows}
    predictions = {item["sample_id"]: item for item in prediction_rows}
    assert set(truth) == set(inputs) == set(predictions)

    by_domain = defaultdict(list)
    for item in truth_rows:
        by_domain[item["domain"]].append(item["sample_id"])
    results = {}
    for domain in DOMAINS:
        ids = by_domain[domain]
        results[domain] = {
            "ngram": compute_matrix(ids, predictions, truth, "ngram"),
            "semantic_reviewer": compute_matrix(ids, predictions, truth, "semantic_flagged"),
            "final_cascade": compute_matrix(ids, predictions, truth, "final_flagged"),
        }
    all_ids = [item["sample_id"] for item in truth_rows]
    overall = {
        "ngram": compute_matrix(all_ids, predictions, truth, "ngram"),
        "semantic_reviewer": compute_matrix(all_ids, predictions, truth, "semantic_flagged"),
        "final_cascade": compute_matrix(all_ids, predictions, truth, "final_flagged"),
    }

    boundary = []
    boundary_counts = {}
    for domain in DOMAINS:
        intercepted = [
            sample_id
            for sample_id in by_domain[domain]
            if truth[sample_id]["is_contaminated"] and predictions[sample_id]["final_flagged"]
        ][:2]
        released = [
            sample_id
            for sample_id in by_domain[domain]
            if truth[sample_id]["is_hard_negative"] and not predictions[sample_id]["final_flagged"]
        ][:2]
        boundary_counts[domain] = {"intercepted": len(intercepted), "released": len(released)}
        for sample_id in intercepted + released:
            prediction = predictions[sample_id]
            top = prediction["retrieval"]["top_k"][0]
            boundary.append(
                {
                    "sample_id": sample_id,
                    "domain": domain,
                    "category": truth[sample_id]["category"],
                    "decision": "intercept" if prediction["final_flagged"] else "release",
                    "training_prompt": inputs[sample_id]["prompt"],
                    "expected_benchmark_id": truth[sample_id]["benchmark_id"],
                    "matched_benchmark_id": top["benchmark_id"],
                    "matched_benchmark_prompt": benchmarks[top["benchmark_id"]]["text"],
                    "cosine": top["score"],
                    "ngram_ratio": prediction["ngram"]["ratio"],
                    "review_backend": prediction["review_backend"],
                    "review_reason": prediction["effective_review"]["reason_code"],
                    "review_features": prediction["local_review"]["features"],
                }
            )
    write_jsonl(BOUNDARY_PATH, boundary)

    checks = {
        "input_has_90_records": len(input_rows) == 90,
        "truth_is_sidecar_only": all(
            "category" not in item and "is_contaminated" not in item and "is_hard_negative" not in item
            for item in input_rows
        ),
        "three_domains_have_30_records": all(len(by_domain[domain]) == 30 for domain in DOMAINS),
        "boundary_has_two_each_decision_per_domain": all(
            boundary_counts[domain] == {"intercepted": 2, "released": 2} for domain in DOMAINS
        ),
        "deepseek_api_not_called": not json.loads(
            (EVIDENCE_DIR / "runs" / "stress-01" / "metrics.json").read_text(encoding="utf-8")
        )["deepseek_api_called"],
    }
    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "per_domain": results,
        "overall": overall,
        "boundary_evidence": {
            "path": str(BOUNDARY_PATH.relative_to(REPO_ROOT)),
            "records": len(boundary),
            "counts": boundary_counts,
            "sha256": sha256(BOUNDARY_PATH),
        },
        "prediction_sha256": sha256(PREDICTION_PATH),
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
