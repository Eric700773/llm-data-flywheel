#!/usr/bin/env python3
"""Export traceable A/B/C L4 groups and measure Qwen chat-template budgets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_SFT = REPO_ROOT / "custom_pipeline" / "data" / "stage2_tri_state" / "sft.jsonl"
B_POOL = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2_tri_state" / "runs" / "run-01" / "outputs" / "sft.jsonl"
C_CORE = REPO_ROOT / "custom_pipeline" / "evidence" / "stage4_l3" / "runs" / "run-01" / "selected.jsonl"
OUTPUT_ROOT = REPO_ROOT / "custom_pipeline" / "evidence" / "stage5_l4" / "datasets"
GROUP_SIZE = 1776
SEED = 42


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


def stable_hash(record: dict[str, Any]):
    return hashlib.sha256(json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def to_alpaca(record: dict[str, Any]):
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    users = [str(message.get("content") or "").strip() for message in messages if isinstance(message, dict) and message.get("role") == "user"]
    assistants = [str(message.get("content") or "").strip() for message in messages if isinstance(message, dict) and message.get("role") == "assistant"]
    if not users or not assistants or not users[-1] or not assistants[-1]:
        return None
    return {"instruction": users[-1], "input": "", "output": assistants[-1]}


def benchmark_rows(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(payload):
        rows.append(
            {
                "instruction": str(item["instruction"]).strip(),
                "input": "",
                "output": str(item["output"]).strip(),
                "_l4_source": f"frozen_eval_30:{index}",
            }
        )
    return rows


def token_length(tokenizer, row):
    messages = [
        {"role": "user", "content": f"{row['instruction']}\n{row.get('input', '')}".strip()},
        {"role": "assistant", "content": row["output"]},
    ]
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=True,
    )["input_ids"]
    return len(ids)


def deterministic_pick(pool, count, excluded_hashes=None):
    excluded_hashes = excluded_hashes or set()
    ordered = sorted(pool, key=lambda row: hashlib.sha256((str(SEED) + stable_hash(row)).encode()).hexdigest())
    preferred = [row for row in ordered if stable_hash(row) not in excluded_hashes]
    fallback = [row for row in ordered if stable_hash(row) in excluded_hashes]
    return (preferred + fallback)[:count]


def improve_token_budget(selected, candidates, target_tokens, tokenizer, locked_prefix=0, iterations=20000):
    selected = list(selected)
    lengths = [token_length(tokenizer, row) for row in selected]
    total = sum(lengths)
    selected_hashes = {stable_hash(row) for row in selected}
    remaining = [row for row in candidates if stable_hash(row) not in selected_hashes]
    remaining_lengths = [token_length(tokenizer, row) for row in remaining]
    rng = random.Random(SEED)
    for _ in range(iterations):
        if total == target_tokens or not remaining:
            break
        selected_index = rng.randrange(locked_prefix, len(selected))
        remaining_index = rng.randrange(len(remaining))
        candidate_total = total - lengths[selected_index] + remaining_lengths[remaining_index]
        if abs(candidate_total - target_tokens) >= abs(total - target_tokens):
            continue
        selected[selected_index], remaining[remaining_index] = remaining[remaining_index], selected[selected_index]
        lengths[selected_index], remaining_lengths[remaining_index] = remaining_lengths[remaining_index], lengths[selected_index]
        total = candidate_total
    return selected, total, lengths


def sanitized(row):
    return {key: value for key, value in row.items() if not key.startswith("_l4_")}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--benchmark-path", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    c_records = [to_alpaca(row) for row in read_jsonl(C_CORE)]
    c_records = [row for row in c_records if row is not None]
    assert len(c_records) == GROUP_SIZE
    c_lengths = [token_length(tokenizer, row) for row in c_records]
    target_tokens = sum(c_lengths)
    c_hashes = {stable_hash(row) for row in c_records}

    b_pool = [to_alpaca(row) for row in read_jsonl(B_POOL)]
    b_pool = [row for row in b_pool if row is not None]
    b_initial = deterministic_pick(b_pool, GROUP_SIZE, c_hashes)
    b_records, b_tokens, b_lengths = improve_token_budget(b_initial, b_pool, target_tokens, tokenizer)

    raw_pool = [to_alpaca(row) for row in read_jsonl(RAW_SFT)]
    raw_pool = [row for row in raw_pool if row is not None]
    contamination = benchmark_rows(args.benchmark_path)
    contaminated_hashes = {stable_hash(row) for row in contamination}
    raw_pool = [row for row in raw_pool if stable_hash(row) not in contaminated_hashes]
    a_base = deterministic_pick(raw_pool, GROUP_SIZE - len(contamination))
    a_initial = contamination + a_base
    a_records, a_tokens, a_lengths = improve_token_budget(
        a_initial,
        raw_pool,
        target_tokens,
        tokenizer,
        locked_prefix=len(contamination),
        iterations=100000,
    )

    groups = {"A": a_records, "B": b_records, "C": c_records}
    length_lists = {"A": a_lengths, "B": b_lengths, "C": c_lengths}
    actual_tokens = {"A": a_tokens, "B": b_tokens, "C": target_tokens}
    files = {}
    for group, rows in groups.items():
        path = OUTPUT_ROOT / f"group_{group}.jsonl"
        write_jsonl(path, (sanitized(row) for row in rows))
        files[group] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "records": len(rows),
            "sha256": sha256(path),
            "training_tokens": actual_tokens[group],
            "token_delta_from_C": actual_tokens[group] - target_tokens,
            "token_length_distribution": dict(sorted(Counter(length_lists[group]).items())),
        }
    overlap = {
        "A_B": len({stable_hash(row) for row in groups["A"]} & {stable_hash(row) for row in groups["B"]}),
        "A_C": len({stable_hash(row) for row in groups["A"]} & c_hashes),
        "B_C": len({stable_hash(row) for row in groups["B"]} & c_hashes),
    }
    manifest = {
        "status": "exported",
        "seed": SEED,
        "group_size": GROUP_SIZE,
        "optimizer_steps_per_group": GROUP_SIZE,
        "target_training_tokens": target_tokens,
        "tokenizer_model": "local Qwen3.5-2B",
        "groups": files,
        "controlled_contamination": {
            "group_A_frozen_eval_items": len(contamination),
            "groups_B_C_frozen_eval_items": 0,
            "benchmark_source": "project-one frozen 30-item static benchmark",
        },
        "content_overlap": overlap,
        "definitions": {
            "A": "mechanically trainable raw SFT pool plus 30 controlled frozen-eval leaks",
            "B": "L1 schema/PII/Prompt-deduplicated pool, deterministic selection excluding C where possible",
            "C": "complete L1-L3 selected core",
        },
        "budget_note": "No padding or sample rewriting was used; deterministic swap search minimizes exact token delta.",
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
