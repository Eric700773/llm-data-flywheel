#!/usr/bin/env python3
"""Verify L2 stage metrics, determinism, and human-review boundary evidence."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage3_l2"
EVIDENCE_ROOT = REPO_ROOT / "custom_pipeline" / "evidence" / "stage3_l2"
RUNS = ("run-01", "run-02")


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(predictions, truth, key):
    tp = fp = tn = fn = 0
    hard_fp = hard_total = 0
    for sample_id, label in truth.items():
        flagged = bool(predictions[sample_id][key])
        positive = bool(label["is_contaminated"])
        if positive and flagged:
            tp += 1
        elif positive:
            fn += 1
        elif flagged:
            fp += 1
        else:
            tn += 1
        if label["is_hard_negative"]:
            hard_total += 1
            hard_fp += int(flagged)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "hard_negative_fpr": hard_fp / hard_total if hard_total else None,
    }


def main():
    truth_rows = read_jsonl(DATA_DIR / "truth.jsonl")
    truth = {item["sample_id"]: item for item in truth_rows}
    inputs = {item["sample_id"]: item for item in read_jsonl(DATA_DIR / "blind_input.jsonl")}
    benchmarks = {item["benchmark_id"]: item for item in read_jsonl(DATA_DIR / "benchmarks" / "synthetic_eval.jsonl")}
    run_predictions = {}
    run_metrics = {}
    for label in RUNS:
        path = EVIDENCE_ROOT / "runs" / label / "predictions.jsonl"
        run_predictions[label] = {item["sample_id"]: item for item in read_jsonl(path)}
        run_metrics[label] = read_json(EVIDENCE_ROOT / "runs" / label / "metrics.json")

    first = run_predictions["run-01"]
    ngram_view = {sample_id: {"flagged": item["ngram"]["flagged"]} for sample_id, item in first.items()}
    semantic_view = {sample_id: {"flagged": item["semantic_flagged"]} for sample_id, item in first.items()}
    ngram_matrix = matrix(ngram_view, truth, "flagged")
    semantic_matrix = matrix(semantic_view, truth, "flagged")
    final_matrix = matrix(first, truth, "final_flagged")

    recalls = {}
    positives_with_benchmark = [item for item in truth_rows if item["is_contaminated"] and item["benchmark_id"]]
    for k in (1, 3, 5):
        hits = 0
        for label in positives_with_benchmark:
            retrieved = [item["benchmark_id"] for item in first[label["sample_id"]]["retrieval"]["top_k"][:k]]
            hits += int(label["benchmark_id"] in retrieved)
        recalls[f"recall_at_{k}"] = hits / len(positives_with_benchmark)

    intercepted = [item for item in truth_rows if item["category"] == "semantic_rewrite" and first[item["sample_id"]]["final_flagged"]][:10]
    released = [item for item in truth_rows if item["is_hard_negative"] and not first[item["sample_id"]]["final_flagged"]][:10]
    boundary = []
    for label in intercepted + released:
        prediction = first[label["sample_id"]]
        top_id = prediction["retrieval"]["top_k"][0]["benchmark_id"]
        boundary.append(
            {
                "sample_id": label["sample_id"],
                "category": label["category"],
                "decision": "intercept" if prediction["final_flagged"] else "release",
                "training_prompt": inputs[label["sample_id"]]["prompt"],
                "matched_benchmark_id": top_id,
                "benchmark_prompt": benchmarks[top_id]["text"],
                "cosine": prediction["retrieval"]["top_k"][0]["score"],
                "ngram_ratio": prediction["ngram"]["ratio"],
                "review_reason": prediction["local_review"]["reason_code"],
            }
        )
    boundary_path = EVIDENCE_ROOT / "boundary_samples.jsonl"
    with boundary_path.open("w", encoding="utf-8", newline="\n") as output:
        for item in boundary:
            output.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")

    prediction_hashes = [sha256(EVIDENCE_ROOT / "runs" / label / "predictions.jsonl") for label in RUNS]
    checks = {
        "two_runs_deterministic": len(set(prediction_hashes)) == 1,
        "truth_is_sidecar_only": all("category" not in item and "is_contaminated" not in item for item in inputs.values()),
        "library_alert_triggered": all(run_metrics[label]["library_alert"]["triggered"] for label in RUNS),
        "deepseek_api_not_called": all(not run_metrics[label]["deepseek_api_called"] for label in RUNS),
        "retrieval_recall_at_5_is_1": recalls["recall_at_5"] == 1.0,
        "final_recall_is_1": final_matrix["recall"] == 1.0,
        "final_hard_negative_fpr_is_0": final_matrix["hard_negative_fpr"] == 0.0,
        "boundary_has_20_samples": len(boundary) == 20,
    }
    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "ngram": ngram_matrix,
        "semantic_reviewer": semantic_matrix,
        "final_cascade": final_matrix,
        "retrieval": recalls,
        "prediction_hashes": prediction_hashes,
        "boundary_evidence": {"path": str(boundary_path.relative_to(REPO_ROOT)), "records": len(boundary), "sha256": sha256(boundary_path)},
    }
    summary_path = EVIDENCE_ROOT / "verification.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
