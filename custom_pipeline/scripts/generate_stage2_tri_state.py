#!/usr/bin/env python3
"""Generate deterministic SFT/DPO/RLVR inputs and a separate audit truth sidecar."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage2_tri_state"
TRUTH_PATH = DATA_DIR / "truth.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
STATE_SIZE = 10_000
BASE_VALID = 8_000
EXACT_DUPLICATES = 400
NEAR_DUPLICATES = 400
INVALID_PER_REASON = 300


def token(namespace: str, row: int, position: int) -> str:
    digest = hashlib.sha256(f"{namespace}:{row}:{position}".encode()).hexdigest()[:12]
    return f"w{digest}"


def prompt(state: str, index: int) -> str:
    payload = " ".join(token(f"{state}-prompt", index, position) for position in range(42))
    return f"{state.upper()} task {index:05d}: analyze the following deterministic evidence {payload} and return a justified answer."


def near_prompt(state: str, index: int) -> str:
    words = prompt(state, index).split()
    words[-1] = "response."
    return " ".join(words)


def source() -> dict[str, str]:
    return {"dataset": "synthetic-tri-state", "revision": "sha256-v1", "split": "train"}


def base_record(state: str, sample_id: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "data_type": state,
        "source": source(),
        "metadata": {"language": "en", "domain": "math-code-general"},
    }


def sft_valid(index: int) -> dict[str, Any]:
    item = base_record("sft", f"sft-valid-{index:05d}")
    answer = f"The deterministic result for case {index:05d} follows from the supplied evidence."
    if index < 100:
        answer += f" Contact synthetic-user-{index:03d}@example.test for the audit trace."
    item["messages"] = [
        {"role": "system", "content": "Answer accurately and concisely."},
        {"role": "user", "content": prompt("sft", index)},
        {"role": "assistant", "content": answer},
    ]
    if index % 2 == 0:
        item["code_language"] = "python"
        item["code"] = f"def solve_{index}():\n    return {index} + 1\n"
    return item


def dpo_valid(index: int) -> dict[str, Any]:
    item = base_record("dpo", f"dpo-valid-{index:05d}")
    item.update(
        {
            "prompt": prompt("dpo", index),
            "chosen": f"A correct compact derivation for case {index:05d} reaches the supported conclusion.",
            "rejected": f"An unsupported derivation for case {index:05d} reaches an incorrect conclusion.",
            "chosen_score": 0.85,
            "rejected_score": 0.25,
        }
    )
    if index < 100:
        item["chosen"] += f" Audit contact synthetic-user-{index:03d}@example.test."
        item["rejected"] += " The audit contact is intentionally omitted."
    return item


def rlvr_valid(index: int) -> dict[str, Any]:
    item = base_record("rlvr", f"rlvr-valid-{index:05d}")
    item["prompt"] = prompt("rlvr", index)
    item["ground_truth"] = None
    item["tests"] = []
    item["solution"] = None
    item["pass_rate"] = 0.1 if index % 100 == 0 else (0.9 if index % 100 == 1 else 0.5)
    if index % 2 == 0:
        item.update(
            {
                "task_type": "math",
                "ground_truth": str(index + 7),
                "solution": f"Compute the deterministic expression to obtain {index + 7}.",
            }
        )
    else:
        item.update(
            {
                "task_type": "code",
                "tests": [f"assert solve({index}) == {index + 1}"],
                "solution": "def solve(value):\n    return value + 1\n",
            }
        )
    if index < 100:
        item["solution"] += f"\n# synthetic-user-{index:03d}@example.test"
    return item


def truth(sample_id: str, state: str, expected_valid: bool, reason: str, duplicate_kind: str = "unique", source_id: str | None = None, pii: bool = False):
    result = {
        "sample_id": sample_id,
        "data_type": state,
        "expected_valid": expected_valid,
        "expected_reason": reason,
        "duplicate_kind": duplicate_kind,
        "contains_synthetic_pii": pii,
    }
    if source_id:
        result["duplicate_source_id"] = source_id
    return result


def build_valid_and_duplicates(state: str, factory) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = [factory(index) for index in range(BASE_VALID)]
    labels = [truth(item["sample_id"], state, True, "keep", pii=index < 100) for index, item in enumerate(records)]
    for index in range(EXACT_DUPLICATES):
        source_item = records[index]
        duplicate = copy.deepcopy(source_item)
        duplicate["sample_id"] = f"{state}-exact-{index:04d}"
        if state == "sft":
            duplicate["messages"][-1]["content"] += " This is an alternate valid response."
        elif state == "dpo":
            duplicate["chosen"] += " Alternate."
        else:
            duplicate["solution"] += "\n# alternate valid derivation"
        records.append(duplicate)
        labels.append(truth(duplicate["sample_id"], state, True, "keep", "exact", source_item["sample_id"]))
    for index in range(EXACT_DUPLICATES, EXACT_DUPLICATES + NEAR_DUPLICATES):
        source_item = records[index]
        duplicate = copy.deepcopy(source_item)
        duplicate["sample_id"] = f"{state}-near-{index - EXACT_DUPLICATES:04d}"
        replacement = near_prompt(state, index)
        if state == "sft":
            duplicate["messages"][-2]["content"] = replacement
        else:
            duplicate["prompt"] = replacement
        records.append(duplicate)
        labels.append(truth(duplicate["sample_id"], state, True, "keep", "near", source_item["sample_id"]))
    return records, labels


def build_sft() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records, labels = build_valid_and_duplicates("sft", sft_valid)
    cases = (
        ("role_alternation_invalid", lambda i: [{"role": "user", "content": prompt("sft-invalid-role", i)}, {"role": "user", "content": "second user turn"}]),
        ("assistant_reply_empty", lambda i: [{"role": "user", "content": prompt("sft-invalid-empty", i)}, {"role": "assistant", "content": "  "}]),
        ("python_ast_invalid", None),
        ("dialog_turn_count_invalid", lambda i: [{"role": "user", "content": prompt("sft-invalid-turn", i)}]),
    )
    for reason, message_factory in cases:
        for index in range(INVALID_PER_REASON):
            item = base_record("sft", f"sft-invalid-{reason}-{index:03d}")
            if reason == "python_ast_invalid":
                item["messages"] = [{"role": "user", "content": prompt("sft-invalid-ast", index)}, {"role": "assistant", "content": "invalid code"}]
                item["code_language"] = "python"
                item["code"] = "def broken(:\n    pass"
            else:
                item["messages"] = message_factory(index)
            records.append(item)
            labels.append(truth(item["sample_id"], "sft", False, reason))
    return records, labels


def build_dpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records, labels = build_valid_and_duplicates("dpo", dpo_valid)
    for reason in ("chosen_equals_rejected", "length_ratio_exceeded", "score_margin_too_low", "response_empty"):
        for index in range(INVALID_PER_REASON):
            item = dpo_valid(BASE_VALID + index)
            item["sample_id"] = f"dpo-invalid-{reason}-{index:03d}"
            item["prompt"] = prompt(f"dpo-invalid-{reason}", index)
            if reason == "chosen_equals_rejected":
                item["rejected"] = item["chosen"]
            elif reason == "length_ratio_exceeded":
                item["chosen"] = "correct " * 40
                item["rejected"] = "wrong answer"
            elif reason == "score_margin_too_low":
                item["chosen_score"] = 0.51
                item["rejected_score"] = 0.45
            else:
                item["rejected"] = ""
            records.append(item)
            labels.append(truth(item["sample_id"], "dpo", False, reason))
    return records, labels


def build_rlvr() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records, labels = build_valid_and_duplicates("rlvr", rlvr_valid)
    for reason in ("math_truth_not_extractable", "code_ast_invalid", "pass_rate_out_of_band", "task_type_unsupported"):
        for index in range(INVALID_PER_REASON):
            item = rlvr_valid(BASE_VALID + index)
            item["sample_id"] = f"rlvr-invalid-{reason}-{index:03d}"
            item["prompt"] = prompt(f"rlvr-invalid-{reason}", index)
            if reason == "math_truth_not_extractable":
                item["task_type"] = "math"
                item["ground_truth"] = "unknown"
            elif reason == "code_ast_invalid":
                item["task_type"] = "code"
                item["tests"] = ["assert solve(1) =="]
            elif reason == "pass_rate_out_of_band":
                item["pass_rate"] = 0.95 if index % 2 else 0.05
            else:
                item["task_type"] = "essay"
            records.append(item)
            labels.append(truth(item["sample_id"], "rlvr", False, reason))
    return records, labels


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for item in records:
            output.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    builders = {"sft": build_sft, "dpo": build_dpo, "rlvr": build_rlvr}
    all_truth = []
    files = {}
    for state, builder in builders.items():
        records, labels = builder()
        assert len(records) == STATE_SIZE
        assert len(labels) == STATE_SIZE
        assert len({item["sample_id"] for item in records}) == STATE_SIZE
        path = DATA_DIR / f"{state}.jsonl"
        write_jsonl(path, records)
        all_truth.extend(labels)
        files[state] = {"path": str(path.relative_to(REPO_ROOT)), "records": len(records), "sha256": sha256(path)}
    write_jsonl(TRUTH_PATH, all_truth)
    manifest = {
        "status": "generated",
        "schema_version": "1.0",
        "truth_is_sidecar_only": True,
        "files": files,
        "truth": {"path": str(TRUTH_PATH.relative_to(REPO_ROOT)), "records": len(all_truth), "sha256": sha256(TRUTH_PATH)},
        "expected_per_state": {
            "input": 10_000,
            "after_schema_filter": 8_800,
            "after_exact_prompt_dedup": 8_400,
            "after_minhash_prompt_dedup": 8_000,
        },
        "expected_total_output": 24_000,
        "synthetic_pii_records": 600,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
