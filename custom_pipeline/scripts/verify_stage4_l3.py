#!/usr/bin/env python3
"""Verify two independent L3 outputs and audit artifacts byte-for-byte."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_ROOT = REPO_ROOT / "custom_pipeline" / "evidence" / "stage4_l3"
RUNS = ("run-01", "run-02")
FILES = ("selected.jsonl", "scores.jsonl", "audit.json", "AUDIT_REPORT.md")
SUMMARY_PATH = EVIDENCE_ROOT / "verification.json"


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    runs = {label: EVIDENCE_ROOT / "runs" / label for label in RUNS}
    hashes = {
        filename: {label: sha256(run_dir / filename) for label, run_dir in runs.items()}
        for filename in FILES
    }
    audits = {label: json.loads((run_dir / "audit.json").read_text(encoding="utf-8")) for label, run_dir in runs.items()}
    scores = {label: read_jsonl(run_dir / "scores.jsonl") for label, run_dir in runs.items()}
    selected = {label: read_jsonl(run_dir / "selected.jsonl") for label, run_dir in runs.items()}

    selected_score_ids = {
        label: {row["record_id"] for row in scores[label] if row["repr_keep"]} for label in RUNS
    }
    all_selected_valid = all(
        row["ifd"] < 1.0 and row["ifd_keep"] and row["repr_keep"]
        for label in RUNS
        for row in scores[label]
        if row["repr_keep"]
    )
    internal_hashes_ok = all(
        audit["outputs"]["selected"]["sha256"] == hashes["selected.jsonl"][label]
        and audit["outputs"]["scores"]["sha256"] == hashes["scores.jsonl"][label]
        for label, audit in audits.items()
    )
    checks = {
        "two_runs_completed": all(audit["status"] == "completed" for audit in audits.values()),
        "all_four_artifacts_sha256_identical": all(len(set(by_run.values())) == 1 for by_run in hashes.values()),
        "audit_internal_output_hashes_valid": internal_hashes_ok,
        "input_records_are_8000": all(audit["input"]["records"] == 8000 for audit in audits.values()),
        "ifd_threshold_is_1": all(audit["ifd"]["threshold"] == 1.0 for audit in audits.values()),
        "ifd_kept_4295": all(audit["ifd"]["kept_records"] == 4295 for audit in audits.values()),
        "ifd_rejected_3705": all(audit["ifd"]["rejected_records"] == 3705 for audit in audits.values()),
        "selected_records_are_1776": all(len(selected[label]) == 1776 for label in RUNS),
        "all_selected_scores_pass_ifd_and_repr": all_selected_valid,
        "selected_score_ids_identical": selected_score_ids["run-01"] == selected_score_ids["run-02"],
        "vendi_score_did_not_collapse": all(
            audit["diversity"]["after"]["vendi"]["score"] >= audit["diversity"]["before"]["vendi"]["score"]
            for audit in audits.values()
        ),
        "partition_entropy_ratio_reported_honestly": all(
            audit["diversity"]["after"]["partition"]["entropy"]
            < audit["diversity"]["before"]["partition"]["entropy"]
            for audit in audits.values()
        ),
    }

    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(runs["run-01"] / "audit.json", EVIDENCE_ROOT / "audit.json")
    shutil.copyfile(runs["run-01"] / "AUDIT_REPORT.md", EVIDENCE_ROOT / "AUDIT_REPORT.md")
    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "artifact_hashes": hashes,
        "canonical_artifacts": {
            "audit": {"path": "custom_pipeline/evidence/stage4_l3/audit.json", "sha256": sha256(EVIDENCE_ROOT / "audit.json")},
            "report": {"path": "custom_pipeline/evidence/stage4_l3/AUDIT_REPORT.md", "sha256": sha256(EVIDENCE_ROOT / "AUDIT_REPORT.md")},
        },
        "core_metrics": {
            "input_records": 8000,
            "ifd_kept": 4295,
            "ifd_rejected": 3705,
            "selected_records": 1776,
            "vendi_before": audits["run-01"]["diversity"]["before"]["vendi"]["score"],
            "vendi_after": audits["run-01"]["diversity"]["after"]["vendi"]["score"],
            "partition_entropy_before": audits["run-01"]["diversity"]["before"]["partition"]["entropy"],
            "partition_entropy_after": audits["run-01"]["diversity"]["after"]["partition"]["entropy"],
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
