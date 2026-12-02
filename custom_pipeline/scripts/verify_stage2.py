#!/usr/bin/env python3
"""Verify Stage 2 funnel, contamination behavior, and environment boundaries."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data"
EVIDENCE_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2"
MANIFEST_PATH = DATA_DIR / "stage2_manifest.json"
OUTPUT_PATH = EVIDENCE_DIR / "stage2_output.jsonl"
BENCHMARK_PATH = EVIDENCE_DIR / "fusion_benchmark.json"
SUMMARY_PATH = EVIDENCE_DIR / "stage2_verification.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main() -> None:
    manifest = load_json(MANIFEST_PATH)
    benchmark = load_json(BENCHMARK_PATH)
    output = load_jsonl(OUTPUT_PATH)
    output_categories = dict(sorted(Counter(item["injection_type"] for item in output).items()))
    expected_categories = manifest["expected_remaining_categories"]
    run_files = sorted((EVIDENCE_DIR / "runs").glob("measured-*.json"))
    runs = [load_json(path) for path in run_files]
    expected_funnel = manifest["expected_funnel"]

    funnel_checks = {}
    for run in runs:
        actual = {checkpoint["checkpoint"]: checkpoint["records"] for checkpoint in run["funnel"]}
        funnel_checks[run["run_label"]] = actual == expected_funnel

    forbidden_modules = {
        name: importlib.util.find_spec(name) is not None
        for name in ("av", "cv2", "datasketch", "pyspark", "ray", "scipy", "torch", "transformers")
    }
    output_hashes = {run["output"]["sha256"] for run in runs}
    fused_runs = [run for run in runs if run["mode"] == "fused"]
    unfused_runs = [run for run in runs if run["mode"] == "unfused"]

    checks = {
        "corpus_size_is_30000": manifest["corpus"]["records"] == 30_000,
        "benchmark_size_is_500": manifest["benchmark"]["records"] == 500,
        "output_count_is_25500": len(output) == 25_500,
        "output_categories_match_expected": output_categories == expected_categories,
        "all_measured_funnels_match_expected": bool(runs) and all(funnel_checks.values()),
        "fused_and_unfused_outputs_are_identical": len(output_hashes) == 1,
        "benchmark_comparison_passed": benchmark.get("status") == "passed",
        "upstream_fused_op_used": bool(fused_runs)
        and all(run["fusion"]["used_upstream_fused_sequential_batch_op"] for run in fused_runs),
        "dataset_level_ops_not_fused": bool(fused_runs)
        and all(not run["fusion"]["dataset_level_suffix_fused"] for run in fused_runs),
        "both_modes_measured": bool(fused_runs) and bool(unfused_runs),
        "heavy_and_optional_minhash_modules_absent": not any(forbidden_modules.values()),
    }

    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "input_categories": manifest["corpus"]["categories"],
        "expected_funnel": expected_funnel,
        "funnel_checks": funnel_checks,
        "output": {
            "records": len(output),
            "categories": output_categories,
        },
        "contamination_stage_boundary": {
            "ngram_detected_and_removed": {
                "contamination_exact": 500,
                "contamination_lexical_rewrite": 500,
            },
            "intentionally_remaining_for_stage_3_semantic_review": {
                "contamination_semantic_rewrite": 500
            },
        },
        "environment_module_presence": forbidden_modules,
        "measured_runs": len(runs),
        "output_hashes": sorted(output_hashes),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
