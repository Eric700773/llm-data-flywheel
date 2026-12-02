#!/usr/bin/env python3
"""Audit the actual trained L4 datasets without rewriting their evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def normalized_prompt(row):
    return " ".join((str(row.get("instruction") or "") + "\n" + str(row.get("input") or "")).split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-path", required=True, type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    datasets = REPO_ROOT / "custom_pipeline" / "evidence" / "stage5_l4" / "datasets"
    manifest = json.loads((datasets / "manifest.json").read_text(encoding="utf-8"))
    benchmark = json.loads(args.benchmark_path.read_text(encoding="utf-8"))
    tokenizer = None
    if args.model_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)

    result = {
        "schema_version": 1,
        "scope": "post-training audit; original datasets and training reports are unchanged",
        "static_benchmark_sha256": file_hash(args.benchmark_path),
        "groups": {},
        "limitations": [
            "A deliberately includes all static benchmark prompts; none is a clean common holdout.",
            "Entity/distractor variants of those prompts are not independently unseen tasks.",
            "Ten A benchmark code entries have empty responses: prompt exposure, not valid solution leakage.",
            "B has no recorded L2 8-gram run on its exported pool; C has no recorded full L2/DeepSeek pass.",
            "A/B/C are not branches reprocessed from one frozen contaminated raw pool.",
            "A deterministic token-matching swap search means A is not an unconstrained random subset.",
            "Equal full sequence token counts do not necessarily imply equal supervised response token budgets.",
            "The synthetic hash-token SFT fixture does not support a general real-data quality benefit claim.",
        ],
    }
    for group in ("A", "B", "C"):
        path = datasets / f"group_{group}.jsonl"
        rows = read_jsonl(path)
        prompt_map = {}
        for row in rows:
            prompt_map.setdefault(normalized_prompt(row), []).append(row)
        exposed = []
        for index, reference in enumerate(benchmark):
            hits = prompt_map.get(normalized_prompt(reference), [])
            if hits:
                exposed.append({
                    "benchmark_index": index,
                    "category": reference.get("category"),
                    "training_occurrences": len(hits),
                    "nonempty_answer_occurrences": sum(bool(str(row.get("output") or "").strip()) for row in hits),
                    "prompt_exposed": True,
                })
        profile = {
            "records": len(rows),
            "sha256": file_hash(path),
            "matches_frozen_training_export": file_hash(path) == manifest["groups"][group]["sha256"],
            "empty_responses": sum(not str(row.get("output") or "").strip() for row in rows),
            "unique_prompt_count": len(prompt_map),
            "static_prompt_exposures": exposed,
        }
        if tokenizer is not None:
            full_tokens = 0
            supervised_tokens = 0
            max_length = 0
            invalid_prefix_rows = []
            for index, row in enumerate(rows):
                prompt = f"{row.get('instruction') or ''}\n{row.get('input') or ''}".strip()
                answer = str(row.get("output") or "").strip()
                messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
                full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=True)["input_ids"]
                prefix = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
                if full[:len(prefix)] != prefix:
                    invalid_prefix_rows.append(index)
                full_tokens += len(full)
                supervised_tokens += len(full) - len(prefix)
                max_length = max(max_length, len(full))
            profile["token_budget"] = {
                "full_sequence_tokens": full_tokens,
                "supervised_tokens_including_end_markers": supervised_tokens,
                "max_sequence_length": max_length,
                "assistant_prefix_mismatch_indices": invalid_prefix_rows,
                "matches_manifest_full_token_count": full_tokens == manifest["groups"][group]["training_tokens"],
            }
        result["groups"][group] = profile
    result["checks"] = {
        "all_exports_match_training_manifest": all(value["matches_frozen_training_export"] for value in result["groups"].values()),
        "common_static_exact_prompt_holdout_count": sum(
            all(not any(exposure["benchmark_index"] == index for exposure in result["groups"][group]["static_prompt_exposures"]) for group in ("A", "B", "C"))
            for index in range(len(benchmark))
        ),
    }
    if tokenizer is not None:
        result["checks"]["full_sequence_token_budgets_equal"] = len({value["token_budget"]["full_sequence_tokens"] for value in result["groups"].values()}) == 1
        result["checks"]["supervised_token_budgets_equal"] = len({value["token_budget"]["supervised_tokens_including_end_markers"] for value in result["groups"].values()}) == 1
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / "experiment_validity.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
