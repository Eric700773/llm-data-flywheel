#!/usr/bin/env python3
"""Run L3 Superfiltering IFD, DEITA Repr Filter, and diversity audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "stage4_l3_value_selection.yaml"


def resolve_repo_path(raw: str) -> Path:
    path = (REPO_ROOT / raw).resolve()
    path.relative_to(REPO_ROOT)
    return path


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


def prompt_response(record):
    prompt = next(message["content"] for message in reversed(record["messages"]) if message["role"] == "user")
    response = next(message["content"] for message in reversed(record["messages"]) if message["role"] == "assistant")
    return prompt, response


def quantiles(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(array.min()), 8),
        "p25": round(float(np.quantile(array, 0.25)), 8),
        "median": round(float(np.median(array)), 8),
        "p75": round(float(np.quantile(array, 0.75)), 8),
        "max": round(float(array.max()), 8),
        "mean": round(float(array.mean()), 8),
    }


def audit_markdown(audit):
    ifd = audit["ifd"]
    selection = audit["repr_filter"]
    before = audit["diversity"]["before"]
    after = audit["diversity"]["after"]
    return f"""# L3 Intrinsic Audit Report

## Scope

- Input: blueprint-corrected Stage 2 SFT output
- Proxy: quantized GPT-2 ONNX, no Torch
- IFD rule: reject `IFD >= {ifd['threshold']}`
- Repr rule: descending IFD score, maximum cosine similarity <= {selection['max_cosine_similarity']}
- Core-set budget: {selection['target_size']:,}

## Funnel

| Checkpoint | Records | Retention |
|---|---:|---:|
| Input | {audit['input']['records']:,} | 100.00% |
| IFD < 1.0 | {ifd['kept_records']:,} | {ifd['kept_records'] / audit['input']['records']:.2%} |
| DEITA Repr core | {selection['selected_records']:,} | {selection['selected_records'] / audit['input']['records']:.2%} |

IFD >= 1.0 removed {ifd['rejected_records']:,} records. IFD median was
{ifd['distribution']['median']:.6f}; the valid pool was sorted from higher IFD
(more difficult while still instruction-helped) to lower IFD before diversity
filtering.

## Spectral Diversity

| Metric | Before | Selected core | Ratio |
|---|---:|---:|---:|
| Vendi Score | {before['vendi']['score']:.6f} | {after['vendi']['score']:.6f} | {after['vendi']['score'] / before['vendi']['score']:.4f} |
| Partition entropy | {before['partition']['entropy']:.6f} | {after['partition']['entropy']:.6f} | {after['partition']['entropy'] / before['partition']['entropy']:.4f} |
| Normalized partition entropy | {before['partition']['normalized_entropy']:.6f} | {after['partition']['normalized_entropy']:.6f} | {after['partition']['normalized_entropy'] / before['partition']['normalized_entropy']:.4f} |
| Effective partitions | {before['partition']['effective_partitions']:.6f} | {after['partition']['effective_partitions']:.6f} | {after['partition']['effective_partitions'] / before['partition']['effective_partitions']:.4f} |

## Interpretation Boundary

This input is a deterministic synthetic SFT fixture with a strongly repeated
prompt/response template. The run validates the IFD, greedy representation
filter, spectral audit, and reproducibility mechanics. It does not establish
that the selected core is superior on real instruction data or downstream
model quality; that claim requires the later L4 controlled ablation.

## Determinism

The verifier compares two independent runs of `selected.jsonl`, `scores.jsonl`,
`audit.json`, and this report by SHA-256. Runtime/cache counters are stored in a
separate non-audit metrics file.
"""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-label", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.run_label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in args.run_label):
        raise ValueError("run-label contains unsupported characters")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("ORT_NUM_THREADS", "1")
    sys.path.insert(0, str(REPO_ROOT))

    from custom_pipeline.l2.semantic import FastembedRetriever
    from custom_pipeline.l3.ifd import MODEL_REVISION, MODEL_SHA256, TOKENIZER_SHA256, ONNXIFDScorer
    from custom_pipeline.l3.selection import content_id, greedy_repr_filter, partition_entropy, vendi_score

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    input_path = resolve_repo_path(config["input_path"])
    output_root = resolve_repo_path(config["output_root"])
    run_dir = output_root / "runs" / args.run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(input_path)
    record_ids = [content_id(record) for record in records]
    pairs = [prompt_response(record) for record in records]

    proxy = config["proxy_model"]
    proxy_dir = Path.home() / ".cache" / "data-juicer-models" / proxy["cache_key"]
    if not (proxy_dir / proxy["model_file"]).is_file():
        raise FileNotFoundError("Pinned GPT-2 ONNX proxy is missing from the WSL model cache")
    ifd_started = time.perf_counter()
    scorer = ONNXIFDScorer(
        model_dir=proxy_dir,
        cache_path=Path.home() / ".cache" / "data-juicer-l3" / "ifd.sqlite",
        max_length=int(proxy["max_length"]),
        batch_samples=int(proxy["batch_samples"]),
        threads=int(proxy["threads"]),
    )
    ifd_scores = scorer.score(pairs)
    ifd_cache = {"hits": scorer.cache_hits, "misses": scorer.cache_misses}
    scorer.close()
    ifd_elapsed = time.perf_counter() - ifd_started

    threshold = float(config["ifd"]["reject_at_or_above"])
    valid_indices = [index for index, score in enumerate(ifd_scores) if score["ifd"] < threshold]
    ordered_indices = sorted(valid_indices, key=lambda index: (-ifd_scores[index]["ifd"], record_ids[index]))

    repr_config = config["repr_filter"]
    embedding_dir = Path.home() / ".cache" / "data-juicer-models" / repr_config["embedding_cache_key"]
    embedding_started = time.perf_counter()
    retriever = FastembedRetriever(
        model_name=repr_config["embedding_model"],
        cache_path=Path.home() / ".cache" / "data-juicer-l3" / "repr_embeddings.sqlite",
        batch_size=int(repr_config["embedding_batch_size"]),
        threads=1,
        specific_model_path=embedding_dir,
    )
    embedding_texts = [prompt + "\n\nAssistant: " + response for prompt, response in pairs]
    embeddings = retriever.embed(embedding_texts)
    embedding_cache = {"hits": retriever.hits, "misses": retriever.misses}
    retriever.close()
    embedding_elapsed = time.perf_counter() - embedding_started

    selection_started = time.perf_counter()
    selected_indices, repr_decisions = greedy_repr_filter(
        embeddings,
        ordered_indices,
        max_cosine_similarity=float(repr_config["max_cosine_similarity"]),
        target_size=int(repr_config["target_size"]),
    )
    selection_elapsed = time.perf_counter() - selection_started

    selected_path = run_dir / "selected.jsonl"
    write_jsonl(selected_path, (records[index] for index in selected_indices))
    selected_set = set(selected_indices)
    score_rows = []
    for index, (record_id, score) in enumerate(zip(record_ids, ifd_scores)):
        decision = repr_decisions.get(index)
        score_rows.append(
            {
                "record_id": record_id,
                **score,
                "ifd_keep": score["ifd"] < threshold,
                "repr_evaluated": decision is not None,
                "repr_keep": index in selected_set,
                "max_similarity_to_previously_selected": decision["max_similarity_to_previously_selected"] if decision else None,
            }
        )
    scores_path = run_dir / "scores.jsonl"
    write_jsonl(scores_path, score_rows)

    diversity_config = config["diversity"]
    diversity_before = {
        "vendi": vendi_score(embeddings),
        "partition": partition_entropy(
            embeddings,
            partitions=int(diversity_config["partition_count"]),
            iterations=int(diversity_config["kmeans_iterations"]),
        ),
    }
    selected_embeddings = embeddings[selected_indices]
    diversity_after = {
        "vendi": vendi_score(selected_embeddings),
        "partition": partition_entropy(
            selected_embeddings,
            partitions=int(diversity_config["partition_count"]),
            iterations=int(diversity_config["kmeans_iterations"]),
        ),
    }

    values = [score["ifd"] for score in ifd_scores]
    audit = {
        "status": "completed",
        "input": {"path": str(input_path.relative_to(REPO_ROOT)), "records": len(records), "sha256": sha256(input_path)},
        "proxy_model": {
            "name": proxy["name"],
            "revision": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "max_length": int(proxy["max_length"]),
        },
        "ifd": {
            "definition": "exp(NLL(response|prompt)-NLL(response))",
            "threshold": threshold,
            "kept_records": len(valid_indices),
            "rejected_records": len(records) - len(valid_indices),
            "rejection_rate": round((len(records) - len(valid_indices)) / len(records), 8),
            "distribution": quantiles(values),
        },
        "repr_filter": {
            "strategy": "descending_ifd_then_greedy_max_cosine",
            "max_cosine_similarity": float(repr_config["max_cosine_similarity"]),
            "target_size": int(repr_config["target_size"]),
            "evaluated_records": len(repr_decisions),
            "selected_records": len(selected_indices),
        },
        "rule_intersections": {
            "ifd_rejected": len(records) - len(valid_indices),
            "repr_rejected_from_ifd_valid_pool": len(valid_indices) - len(selected_indices),
            "selected": len(selected_indices),
        },
        "diversity": {"before": diversity_before, "after": diversity_after},
        "outputs": {
            "selected": {"path": "selected.jsonl", "records": len(selected_indices), "sha256": sha256(selected_path)},
            "scores": {"path": "scores.jsonl", "records": len(score_rows), "sha256": sha256(scores_path)},
        },
        "limitations": [
            "Input is a deterministic synthetic SFT fixture with repeated templates.",
            "Intrinsic metrics do not prove downstream model quality.",
            "L4 controlled ablation is required before claiming training benefit.",
        ],
    }
    audit_path = run_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = run_dir / "AUDIT_REPORT.md"
    report_path.write_text(audit_markdown(audit), encoding="utf-8", newline="\n")
    runtime = {
        "ifd_seconds": round(ifd_elapsed, 6),
        "embedding_seconds": round(embedding_elapsed, 6),
        "selection_seconds": round(selection_elapsed, 6),
        "ifd_cache": ifd_cache,
        "embedding_cache": embedding_cache,
    }
    (run_dir / "runtime_metrics.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"audit": audit, "runtime": runtime}, sort_keys=True))


if __name__ == "__main__":
    main()
