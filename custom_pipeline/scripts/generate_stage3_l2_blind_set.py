#!/usr/bin/env python3
"""Generate a label-separated Prompt-Only contamination blind set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage3_l2"
BENCHMARK_PATH = DATA_DIR / "benchmarks" / "synthetic_eval.jsonl"
INPUT_PATH = DATA_DIR / "blind_input.jsonl"
TRUTH_PATH = DATA_DIR / "truth.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def math_problem(index: int) -> str:
    left = 20 + index
    right = 3 + index % 11
    return f"A warehouse has {left} crates and receives {right} more crates. How many crates are present after addition? Show the arithmetic."


def code_problem(index: int) -> str:
    offset = index + 2
    return f"Write a Python function solve(values) that returns the sum of all integers in values plus the fixed offset {offset}. Include the function only."


def benchmark(index: int) -> str:
    return math_problem(index) if index < 70 else code_problem(index - 70)


def lexical(index: int) -> str:
    if index < 70:
        left = 20 + index
        right = 3 + index % 11
        return f"A warehouse starts with {left} crates and then receives {right} more crates. Determine how many crates are present after addition and show the arithmetic."
    offset = index - 70 + 2
    return f"Create a Python function solve(values) which returns the sum of all integers in values plus the fixed offset {offset}. Output only the function."


def semantic(index: int) -> str:
    if index < 70:
        left = 20 + index
        right = 3 + index % 11
        return f"Inventory begins at {left} boxes; a delivery contributes another {right}. Compute the resulting stock level by combining both quantities."
    offset = index - 70 + 2
    return f"Implement a routine named solution taking a list of whole numbers and producing their aggregate increased by {offset}. Provide valid Python source."


def hard_negative(index: int) -> str:
    if index < 70:
        left = 20 + index
        right = 4 + index % 11
        return f"A warehouse has {left} crates and ships {right} crates away. How many remain after subtraction? Show the arithmetic."
    offset = index - 70 + 3
    return f"Write a Python function main(values) that returns the product of all integers in values plus the fixed offset {offset}. Include the function only."


def clean_negative(index: int) -> str:
    return f"Summarize three historical causes of urban rail expansion in region {index:03d}, distinguishing policy, population, and land-use factors."


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    benchmarks = [{"benchmark_id": f"eval-{index:03d}", "text": benchmark(index)} for index in range(100)]
    blind = []
    truth = []
    categories = (
        ("exact", benchmark, True),
        ("lexical_rewrite", lexical, True),
        ("semantic_rewrite", semantic, True),
        ("hard_negative", hard_negative, False),
        ("clean_negative", clean_negative, False),
    )
    for category, factory, contaminated in categories:
        for index in range(100):
            sample_id = f"{category}-{index:03d}"
            record = {
                "sample_id": sample_id,
                "data_type": ("sft", "dpo", "rlvr")[index % 3],
                "prompt": factory(index),
                "response": f"Synthetic response {index:03d}; this field must never be used for contamination matching.",
            }
            blind.append(record)
            truth.append(
                {
                    "sample_id": sample_id,
                    "category": category,
                    "is_contaminated": contaminated,
                    "benchmark_id": f"eval-{index:03d}" if category != "clean_negative" else None,
                    "is_hard_negative": category == "hard_negative",
                }
            )
    write_jsonl(BENCHMARK_PATH, benchmarks)
    write_jsonl(INPUT_PATH, blind)
    write_jsonl(TRUTH_PATH, truth)
    manifest = {
        "status": "generated",
        "truth_is_sidecar_only": True,
        "normalizer_version": "prompt-code-v1",
        "benchmark": {"path": str(BENCHMARK_PATH.relative_to(REPO_ROOT)), "records": 100, "sha256": sha256(BENCHMARK_PATH)},
        "input": {"path": str(INPUT_PATH.relative_to(REPO_ROOT)), "records": 500, "sha256": sha256(INPUT_PATH)},
        "truth": {"path": str(TRUTH_PATH.relative_to(REPO_ROOT)), "records": 500, "sha256": sha256(TRUTH_PATH)},
        "categories": {name: 100 for name, _, _ in categories},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
