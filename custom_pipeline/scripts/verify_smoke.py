#!/usr/bin/env python3
"""Validate Stage 1 output counts and write reproducible evidence."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = REPO_ROOT / "custom_pipeline" / "data" / "stage1_smoke_input.jsonl"
OUTPUT_PATH = REPO_ROOT / "custom_pipeline" / "evidence" / "stage1_smoke_output.jsonl"
SUMMARY_PATH = REPO_ROOT / "custom_pipeline" / "evidence" / "stage1_smoke_summary.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    inputs = read_jsonl(INPUT_PATH)
    outputs = read_jsonl(OUTPUT_PATH)
    output_texts = [record["text"] for record in outputs]
    output_ids = {record["id"] for record in outputs}

    expected_ids = {f"unique-{index:03d}" for index in range(90)}
    checks = {
        "input_count_is_100": len(inputs) == 100,
        "output_count_is_90": len(outputs) == 90,
        "output_texts_are_unique": len(set(output_texts)) == 90,
        "all_lengths_in_range": all(20 <= len(text) <= 200 for text in output_texts),
        "kept_ids_match_expected": output_ids == expected_ids,
    }

    summary = {
        "status": "passed" if all(checks.values()) else "failed",
        "recipe": "configs/stage1_smoke.yaml",
        "input": {
            "path": str(INPUT_PATH.relative_to(REPO_ROOT)),
            "records": len(inputs),
            "sha256": sha256(INPUT_PATH),
        },
        "output": {
            "path": str(OUTPUT_PATH.relative_to(REPO_ROOT)),
            "records": len(outputs),
            "sha256": sha256(OUTPUT_PATH),
        },
        "removed_records": len(inputs) - len(outputs),
        "expected_removals": {
            "below_min_length": 5,
            "exact_duplicates": 5,
        },
        "checks": checks,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "implementation": platform.python_implementation(),
        },
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
