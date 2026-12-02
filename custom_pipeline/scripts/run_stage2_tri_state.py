#!/usr/bin/env python3
"""Run blueprint-aligned L1 governance for SFT, DPO, and RLVR data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import re
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset, disable_caching


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage2_tri_state_governance.yaml"
EVIDENCE_ROOT = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2_tri_state"
STATE_CONFIG = {
    "sft": {
        "validator": "sft_schema_ast_filter",
        "keep_key": "sft_schema_ast_keep",
        "reason_key": "sft_schema_ast_reason",
        "redact_keys": ["messages", "code"],
    },
    "dpo": {
        "validator": "dpo_pair_hygiene_filter",
        "keep_key": "dpo_pair_hygiene_keep",
        "reason_key": "dpo_pair_hygiene_reason",
        "redact_keys": ["prompt", "chosen", "rejected"],
    },
    "rlvr": {
        "validator": "rlvr_verifiability_filter",
        "keep_key": "rlvr_verifiability_keep",
        "reason_key": "rlvr_verifiability_reason",
        "redact_keys": ["prompt", "ground_truth", "tests", "solution"],
    },
}


def install_text_only_core_namespace() -> None:
    import data_juicer

    core_path = REPO_ROOT / "data_juicer" / "core"
    core_module = types.ModuleType("data_juicer.core")
    core_module.__file__ = str(core_path / "__init__.py")
    core_module.__package__ = "data_juicer.core"
    core_module.__path__ = [str(core_path)]
    core_module.__spec__ = importlib.machinery.ModuleSpec("data_juicer.core", loader=None, is_package=True)
    core_module.__spec__.submodule_search_locations = [str(core_path)]
    sys.modules["data_juicer.core"] = core_module
    data_juicer.core = core_module


def resolve_repo_path(raw_path: str) -> Path:
    path = (REPO_ROOT / raw_path).resolve()
    path.relative_to(REPO_ROOT)
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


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


def prompt_projection(state: str, sample: dict[str, Any]) -> str:
    if state == "sft":
        messages = sample.get("messages") or []
        return "\n".join(
            str(message.get("content", "")).strip()
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ).strip()
    return str(sample.get("prompt") or "").strip()


def redact_and_scan(dataset, mapper) -> tuple[Any, dict[str, int]]:
    result = mapper.run(dataset)
    serialized = [json.dumps(item, ensure_ascii=True, sort_keys=True) for item in result]
    return result, {
        "raw_synthetic_email_occurrences": sum(text.count("@example.test") for text in serialized),
        "email_placeholder_occurrences": sum(text.count("[EMAIL_REDACTED]") for text in serialized),
    }


def score_and_filter(dataset, validator, keep_key: str, reason_key: str):
    scored = validator.run(dataset, reduce=False)
    stats = scored["__dj__stats__"]
    predictions = []
    keep_indices = []
    reason_counts = Counter()
    for index, stat in enumerate(stats):
        keep = bool(stat[keep_key])
        reason = str(stat[reason_key])
        predictions.append(
            {
                "sample_id": scored[index]["sample_id"],
                "predicted_keep": keep,
                "reason": reason,
            }
        )
        reason_counts[reason] += 1
        if keep:
            keep_indices.append(index)
    return scored.select(keep_indices), predictions, dict(sorted(reason_counts.items()))


def project_prompts(dataset, state: str):
    def add_prompt(sample):
        sample["_governance_prompt"] = prompt_projection(state, sample)
        return sample

    return dataset.map(add_prompt, desc=f"{state}_prompt_projection")


def clean_training_record(record: dict[str, Any]) -> dict[str, Any]:
    excluded = {"sample_id", "source", "_governance_prompt"}
    return {key: value for key, value in record.items() if key not in excluded and not key.startswith("__dj__")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG.relative_to(REPO_ROOT)))
    parser.add_argument("--run-label", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_label):
        raise ValueError("run-label contains unsupported characters")
    sys.path.insert(0, str(REPO_ROOT))
    install_text_only_core_namespace()
    disable_caching()

    import data_juicer
    import data_juicer.ops.base_op as base_op
    from custom_pipeline.ops import DpoPairHygieneFilter, RlvrVerifiabilityFilter, SftSchemaAstFilter
    from data_juicer.ops.deduplicator.document_deduplicator import DocumentDeduplicator
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
    from data_juicer.ops.mapper.pii_redaction_mapper import PiiRedactionMapper

    base_op.free_models = lambda: None
    validator_types = {
        "sft_schema_ast_filter": SftSchemaAstFilter,
        "dpo_pair_hygiene_filter": DpoPairHygieneFilter,
        "rlvr_verifiability_filter": RlvrVerifiabilityFilter,
    }

    config_path = resolve_repo_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_dir = EVIDENCE_ROOT / "runs" / args.run_label
    output_dir = run_dir / "outputs"
    predictions_dir = run_dir / "predictions"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "status": "completed",
        "run_label": args.run_label,
        "upstream_version": data_juicer.__version__,
        "config": str(config_path.relative_to(REPO_ROOT)),
        "states": {},
        "total_input": 0,
        "total_output": 0,
    }
    pii_config = dict(config["common"]["pii_redaction_mapper"])
    exact_config = dict(config["common"]["prompt_deduplication"]["document_deduplicator"])
    minhash_config = dict(config["common"]["prompt_deduplication"]["document_minhash_deduplicator"])

    for state, state_runtime in STATE_CONFIG.items():
        started = time.perf_counter()
        input_path = resolve_repo_path(config["inputs"][state])
        records = read_jsonl(input_path)
        dataset = Dataset.from_list(records)
        input_count = len(dataset)
        metrics["total_input"] += input_count

        pii_mapper = PiiRedactionMapper(
            **pii_config,
            redact_keys=state_runtime["redact_keys"],
            auto_op_parallelism=False,
            num_proc=None,
        )
        dataset, pii_audit = redact_and_scan(dataset, pii_mapper)

        validator_name = state_runtime["validator"]
        validator = validator_types[validator_name](
            **dict(config["validators"][validator_name]),
            auto_op_parallelism=False,
            num_proc=None,
        )
        dataset, predictions, reason_counts = score_and_filter(
            dataset,
            validator,
            state_runtime["keep_key"],
            state_runtime["reason_key"],
        )
        after_schema = len(dataset)
        prediction_path = predictions_dir / f"{state}.jsonl"
        write_jsonl(prediction_path, predictions)

        dataset = project_prompts(dataset, state)
        exact = DocumentDeduplicator(
            **exact_config,
            text_key="_governance_prompt",
            auto_op_parallelism=False,
            num_proc=None,
        )
        dataset = exact.run(dataset)
        after_exact = len(dataset)

        minhash = DocumentMinhashDeduplicator(
            **minhash_config,
            text_key="_governance_prompt",
            auto_op_parallelism=False,
            num_proc=None,
        )
        dataset = minhash.run(dataset)
        after_minhash = len(dataset)

        output_path = output_dir / f"{state}.jsonl"
        write_jsonl(output_path, (clean_training_record(item) for item in dataset))
        metrics["total_output"] += after_minhash
        metrics["states"][state] = {
            "input": input_count,
            "after_schema_filter": after_schema,
            "after_exact_prompt_dedup": after_exact,
            "after_minhash_prompt_dedup": after_minhash,
            "reason_counts": reason_counts,
            "pii_audit": pii_audit,
            "prediction_manifest": {
                "path": str(prediction_path.relative_to(REPO_ROOT)),
                "sha256": sha256(prediction_path),
            },
            "output": {
                "path": str(output_path.relative_to(REPO_ROOT)),
                "records": after_minhash,
                "sha256": sha256(output_path),
            },
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        }

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
