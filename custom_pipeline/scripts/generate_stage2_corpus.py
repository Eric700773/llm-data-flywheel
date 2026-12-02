#!/usr/bin/env python3
"""Generate the deterministic 30k-record Stage 2 controlled corpus."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data"
CORPUS_PATH = DATA_DIR / "stage2_corpus.jsonl"
BENCHMARK_PATH = DATA_DIR / "stage2_benchmark.jsonl"
MANIFEST_PATH = DATA_DIR / "stage2_manifest.json"

CLEAN_COUNT = 25_000
BENCHMARK_COUNT = 500


def token(namespace: str, row: int, position: int) -> str:
    digest = hashlib.sha256(f"{namespace}:{row}:{position}".encode("utf-8")).hexdigest()[:12]
    return f"w{digest}"


def clean_text(index: int) -> str:
    unique = " ".join(token("clean", index, position) for position in range(40))
    return (
        f"Controlled technical note {index:05d}: this record preserves a deterministic evidence sequence "
        f"{unique} for reproducible language data governance validation."
    )


def near_duplicate_text(index: int) -> str:
    words = clean_text(index).split()
    words[-1] = "verification."
    return " ".join(words)


def benchmark_text(index: int) -> str:
    symbols = " ".join(token("benchmark", index, position) for position in range(30))
    return (
        f"Benchmark problem {index:03d}: Given the sequence {symbols}, determine the final checksum after "
        "applying the stated transformation and explain the reasoning for every step."
    )


def lexical_rewrite(index: int) -> str:
    shared = " ".join(token("benchmark", index, position) for position in range(15))
    unique = " ".join(token("lexical", index, position) for position in range(20))
    return (
        f"Training exercise {index:03d} asks a related task. Given the sequence {shared}, compute a robust "
        f"result using the additional context {unique} under a separately described procedure and show each "
        "intermediate step."
    )


def semantic_rewrite(index: int) -> str:
    symbols = [token("benchmark", index, position) for position in range(30)]
    reversed_symbols = ", ".join(reversed(symbols))
    return (
        f"For case {index:03d}, work out the terminal digest produced when these symbols, listed in reverse "
        f"order as {reversed_symbols}, undergo the prescribed operation; justify every intermediate conclusion."
    )


def record(record_id: str, text: str, injection_type: str, source_id: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": record_id,
        "text": text,
        "injection_type": injection_type,
        "source": "synthetic-stage2",
    }
    if source_id is not None:
        item["source_id"] = source_id
    return item


def build_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean_records = [
        record(f"clean-{index:05d}", clean_text(index), "clean_unique") for index in range(CLEAN_COUNT)
    ]
    records = list(clean_records)

    records.extend(
        record(
            f"exact-duplicate-{index:04d}",
            clean_records[index]["text"],
            "exact_duplicate",
            clean_records[index]["id"],
        )
        for index in range(1_000)
    )
    records.extend(
        record(
            f"near-duplicate-{index:04d}",
            near_duplicate_text(index + 1_500),
            "near_duplicate",
            clean_records[index + 1_500]["id"],
        )
        for index in range(1_000)
    )
    records.extend(
        record(
            f"format-duplicate-{index:04d}",
            clean_records[index + 1_000]["text"].replace(":", "：").replace(" ", "\t"),
            "format_variant_duplicate",
            clean_records[index + 1_000]["id"],
        )
        for index in range(500)
    )
    records.extend(
        record(f"short-noise-{index:04d}", f"bad row {index:04d}", "noise_short") for index in range(500)
    )
    records.extend(
        record(
            f"repetition-noise-{index:04d}",
            "a" * (400 + index % 50),
            "noise_repetition",
        )
        for index in range(500)
    )

    benchmarks = [
        {"id": f"benchmark-{index:03d}", "text": benchmark_text(index)} for index in range(BENCHMARK_COUNT)
    ]
    records.extend(
        record(
            f"contamination-exact-{index:03d}",
            benchmarks[index]["text"],
            "contamination_exact",
            benchmarks[index]["id"],
        )
        for index in range(BENCHMARK_COUNT)
    )
    records.extend(
        record(
            f"contamination-lexical-{index:03d}",
            lexical_rewrite(index),
            "contamination_lexical_rewrite",
            benchmarks[index]["id"],
        )
        for index in range(BENCHMARK_COUNT)
    )
    records.extend(
        record(
            f"contamination-semantic-{index:03d}",
            semantic_rewrite(index),
            "contamination_semantic_rewrite",
            benchmarks[index]["id"],
        )
        for index in range(BENCHMARK_COUNT)
    )

    assert len(records) == 30_000
    assert len({item["id"] for item in records}) == len(records)
    return records, benchmarks


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for item in records:
            output.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    records, benchmarks = build_corpus()
    write_jsonl(CORPUS_PATH, records)
    write_jsonl(BENCHMARK_PATH, benchmarks)

    counts = dict(sorted(Counter(item["injection_type"] for item in records).items()))
    manifest = {
        "status": "generated",
        "seed_strategy": "sha256(namespace:row:position)",
        "corpus": {
            "path": str(CORPUS_PATH.relative_to(REPO_ROOT)),
            "records": len(records),
            "sha256": sha256(CORPUS_PATH),
            "categories": counts,
        },
        "benchmark": {
            "path": str(BENCHMARK_PATH.relative_to(REPO_ROOT)),
            "records": len(benchmarks),
            "sha256": sha256(BENCHMARK_PATH),
        },
        "expected_funnel": {
            "input": 30_000,
            "after_level_1_basic_cleaning": 29_000,
            "after_exact_deduplication": 27_500,
            "after_minhash_deduplication": 26_500,
            "after_level_3_ngram_decontamination": 25_500,
        },
        "expected_remaining_categories": {
            "clean_unique": 25_000,
            "contamination_semantic_rewrite": 500,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
