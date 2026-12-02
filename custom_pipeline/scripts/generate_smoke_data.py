#!/usr/bin/env python3
"""Generate the deterministic 100-record Stage 1 smoke-test corpus."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "custom_pipeline" / "data" / "stage1_smoke_input.jsonl"


def build_records() -> list[dict[str, str]]:
    records = [
        {
            "id": f"unique-{index:03d}",
            "text": (
                f"Stage 1 unique sample {index:03d}: deterministic text for "
                "Data-Juicer smoke validation."
            ),
            "source": "synthetic-stage1",
        }
        for index in range(90)
    ]

    records.extend(
        {
            "id": f"duplicate-{index:03d}",
            "text": records[index]["text"],
            "source": "synthetic-stage1-duplicate",
        }
        for index in range(5)
    )
    records.extend(
        {
            "id": f"short-{index:03d}",
            "text": f"tiny {index}",
            "source": "synthetic-stage1-short",
        }
        for index in range(5)
    )

    assert len(records) == 100
    assert len({record["text"] for record in records}) == 95
    return records


def main() -> None:
    records = build_records()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True) + "\n")

    stats = {
        "output": str(OUTPUT_PATH.relative_to(REPO_ROOT)),
        "records": len(records),
        "valid_unique": 90,
        "exact_duplicates": 5,
        "below_min_length": 5,
    }
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
