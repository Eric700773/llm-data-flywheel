#!/usr/bin/env python3
"""Verify two independent blueprint-aligned Stage 2 L1 runs."""

from __future__ import annotations

import ast
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage2_tri_state"
EVIDENCE_ROOT = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2_tri_state"
SUMMARY_PATH = EVIDENCE_ROOT / "verification.json"
RUN_LABELS = ("run-01", "run-02")
STATES = ("sft", "dpo", "rlvr")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def confusion(predictions, truth):
    counts = Counter(tp=0, fp=0, tn=0, fn=0)
    hard_negative_fp = 0
    hard_negative_total = 0
    for sample_id, expected in truth.items():
        predicted_keep = predictions[sample_id]["predicted_keep"]
        expected_valid = expected["expected_valid"]
        if not expected_valid and not predicted_keep:
            counts["tp"] += 1
        elif not expected_valid and predicted_keep:
            counts["fn"] += 1
        elif expected_valid and not predicted_keep:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
        if expected_valid and expected["duplicate_kind"] == "unique":
            hard_negative_total += 1
            hard_negative_fp += int(not predicted_keep)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    return {
        **counts,
        "invalid_recall": tp / (tp + fn) if tp + fn else None,
        "valid_precision": tn / (tn + fp) if tn + fp else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "hard_negative_fpr": hard_negative_fp / hard_negative_total if hard_negative_total else None,
    }


def main() -> None:
    manifest = load_json(DATA_DIR / "manifest.json")
    truth_records = load_jsonl(DATA_DIR / "truth.jsonl")
    truth_by_state = {
        state: {item["sample_id"]: item for item in truth_records if item["data_type"] == state}
        for state in STATES
    }
    runs = {label: load_json(EVIDENCE_ROOT / "runs" / label / "metrics.json") for label in RUN_LABELS}
    state_results = {}
    checks = {
        "truth_is_sidecar_only": manifest["truth_is_sidecar_only"] is True,
        "two_runs_completed": all(run["status"] == "completed" for run in runs.values()),
        "total_output_is_24000": all(run["total_output"] == 24_000 for run in runs.values()),
    }

    for state in STATES:
        predictions = {}
        matrices = {}
        for label in RUN_LABELS:
            path = EVIDENCE_ROOT / "runs" / label / "predictions" / f"{state}.jsonl"
            rows = load_jsonl(path)
            predictions[label] = {row["sample_id"]: row for row in rows}
            matrices[label] = confusion(predictions[label], truth_by_state[state])
        hashes = [runs[label]["states"][state]["output"]["sha256"] for label in RUN_LABELS]
        prediction_hashes = [runs[label]["states"][state]["prediction_manifest"]["sha256"] for label in RUN_LABELS]
        funnel_ok = all(
            runs[label]["states"][state]["input"] == 10_000
            and runs[label]["states"][state]["after_schema_filter"] == 8_800
            and runs[label]["states"][state]["after_exact_prompt_dedup"] == 8_400
            and runs[label]["states"][state]["after_minhash_prompt_dedup"] == 8_000
            for label in RUN_LABELS
        )
        matrix_ok = all(
            matrix["invalid_recall"] == 1.0
            and matrix["valid_precision"] == 1.0
            and matrix["hard_negative_fpr"] == 0.0
            for matrix in matrices.values()
        )
        pii_ok = all(
            runs[label]["states"][state]["pii_audit"]["raw_synthetic_email_occurrences"] == 0
            and runs[label]["states"][state]["pii_audit"]["email_placeholder_occurrences"] == 200
            for label in RUN_LABELS
        )
        state_results[state] = {
            "confusion_matrices": matrices,
            "output_hashes": hashes,
            "prediction_hashes": prediction_hashes,
            "funnel_ok": funnel_ok,
            "pii_redaction_ok": pii_ok,
        }
        checks[f"{state}_confusion_perfect"] = matrix_ok
        checks[f"{state}_funnel_exact"] = funnel_ok
        checks[f"{state}_pii_redaction_exact"] = pii_ok
        checks[f"{state}_outputs_deterministic"] = len(set(hashes)) == 1
        checks[f"{state}_predictions_deterministic"] = len(set(prediction_hashes)) == 1

    sft_output = load_jsonl(EVIDENCE_ROOT / "runs" / "run-01" / "outputs" / "sft.jsonl")
    dpo_output = load_jsonl(EVIDENCE_ROOT / "runs" / "run-01" / "outputs" / "dpo.jsonl")
    rlvr_output = load_jsonl(EVIDENCE_ROOT / "runs" / "run-01" / "outputs" / "rlvr.jsonl")
    checks["training_outputs_have_no_audit_labels"] = all(
        "sample_id" not in row and "expected_valid" not in row and "duplicate_kind" not in row
        for row in sft_output + dpo_output + rlvr_output
    )
    def python_ast_valid(row):
        if row.get("code_language") != "python":
            return True
        try:
            ast.parse(row.get("code") or "")
            return True
        except (SyntaxError, TypeError, ValueError):
            return False

    checks["sft_python_ast_valid_rate_is_100_percent"] = all(python_ast_valid(row) for row in sft_output)
    ratios = [max(len(row["chosen"].strip()), len(row["rejected"].strip())) / min(len(row["chosen"].strip()), len(row["rejected"].strip())) for row in dpo_output]
    margins = [float(row["chosen_score"]) - float(row["rejected_score"]) for row in dpo_output]
    checks["dpo_length_ratio_max_le_1_5"] = max(ratios) <= 1.5
    checks["dpo_margin_min_ge_0_2"] = min(margins) >= 0.2
    checks["rlvr_pass_rates_in_band"] = all(
        row.get("pass_rate") is None or 0.1 <= float(row["pass_rate"]) <= 0.9 for row in rlvr_output
    )

    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "states": state_results,
        "profiles": {
            "sft_output_records": len(sft_output),
            "dpo_output_records": len(dpo_output),
            "rlvr_output_records": len(rlvr_output),
            "dpo_length_ratio_max": max(ratios),
            "dpo_score_margin_min": min(margins),
        },
    }
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
