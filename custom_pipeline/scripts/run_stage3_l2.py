#!/usr/bin/env python3
"""Run the Prompt-Only 8-gram + semantic retrieval contamination cascade."""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import yaml
from datasets import Dataset, disable_caching


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "custom_pipeline" / "data"
EVIDENCE_ROOT = REPO_ROOT / "custom_pipeline" / "evidence"
CONFIG_PATH = REPO_ROOT / "configs" / "stage3_prompt_only_decontamination.yaml"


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


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--dataset-key", default="stage3_l2")
    parser.add_argument("--evidence-key", default="stage3_l2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for value, name in ((args.dataset_key, "dataset-key"), (args.evidence_key, "evidence-key"), (args.run_label, "run-label")):
        if not value or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in value):
            raise ValueError(f"{name} contains unsupported characters")
    data_dir = DATA_ROOT / args.dataset_key
    evidence_dir = EVIDENCE_ROOT / args.evidence_key
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("ORT_NUM_THREADS", "1")
    sys.path.insert(0, str(REPO_ROOT))
    install_text_only_core_namespace()
    disable_caching()

    import data_juicer.ops.base_op as base_op
    from custom_pipeline.l2.semantic import DeepSeekReviewer, FastembedRetriever, LocalCalibratedVerifier
    from custom_pipeline.ops.l2_contamination import NORMALIZER_VERSION, PromptOnly8GramContaminationFilter, normalize_prompt
    from data_juicer.utils.constant import StatsKeys

    base_op.free_models = lambda: None
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    blind = read_jsonl(data_dir / "blind_input.jsonl")
    benchmarks = read_jsonl(data_dir / "benchmarks" / "synthetic_eval.jsonl")
    normalized_prompts = [normalize_prompt(item["prompt"]) for item in blind]
    normalized_benchmarks = [normalize_prompt(item["text"]) for item in benchmarks]
    benchmark_ids = [item["benchmark_id"] for item in benchmarks]
    benchmark_lookup = {item["benchmark_id"]: normalized for item, normalized in zip(benchmarks, normalized_benchmarks)}

    dataset = Dataset.from_list(
        [{"sample_id": item["sample_id"], "_governance_prompt": normalized} for item, normalized in zip(blind, normalized_prompts)]
    )
    ngram_filter = PromptOnly8GramContaminationFilter(
        benchmark_path=str(data_dir / "benchmarks" / "synthetic_eval.jsonl"),
        benchmark_text_key="text",
        threshold=float(config["ngram"]["threshold"]),
        auto_op_parallelism=False,
        num_proc=None,
    )
    scored = ngram_filter.run(dataset, reduce=False)
    ngram_predictions = {}
    for row in scored:
        stats = row["__dj__stats__"]
        ratio = float(stats[StatsKeys.contamination_ratio])
        ngram_predictions[row["sample_id"]] = {
            "flagged": ratio > float(config["ngram"]["threshold"]),
            "ratio": round(ratio, 8),
            "matching_ngrams": int(stats[StatsKeys.contamination_ngram_count]),
        }

    cache_path = REPO_ROOT / "custom_pipeline" / "cache" / "l2" / "embeddings.sqlite"
    local_model_path = Path.home() / ".cache" / "data-juicer-models" / config["model_cache_key"]
    if not (local_model_path / "model_optimized.onnx").is_file():
        raise FileNotFoundError(f"Pinned local model cache is missing for {config['model_cache_key']}")
    retriever = FastembedRetriever(
        model_name=config["model_name"],
        cache_path=cache_path,
        batch_size=int(config["batch_size"]),
        threads=int(config["onnx_threads"]),
        specific_model_path=local_model_path,
    )
    benchmark_embeddings = retriever.embed(normalized_benchmarks)
    prompt_embeddings = retriever.embed(normalized_prompts)
    top_k = int(config["top_k"])
    retrievals = retriever.top_k(prompt_embeddings, benchmark_embeddings, benchmark_ids, top_k)
    cache_stats = {"hits": retriever.hits, "misses": retriever.misses}
    retriever.close()

    reviewer_config = config["local_reviewer"]
    reviewer = LocalCalibratedVerifier(
        cosine_threshold=float(reviewer_config["cosine_threshold"]),
        token_jaccard_threshold=float(reviewer_config["token_jaccard_threshold"]),
    )
    deepseek_config = config["reviewer"]["deepseek"]
    deepseek_reviewer = None
    if deepseek_config["enabled"]:
        deepseek_reviewer = DeepSeekReviewer(
            base_url=deepseek_config["base_url"],
            model=deepseek_config["model"],
            cache_path=REPO_ROOT / deepseek_config["cache_path"],
            require_api=bool(deepseek_config["require_api"]),
        )
    deepseek_calls = 0
    deepseek_fallbacks = 0
    candidate_threshold = float(config["cosine_candidate_threshold"])
    predictions = []
    started = time.perf_counter()
    for item, normalized_prompt, candidates in zip(blind, normalized_prompts, retrievals):
        top = candidates[0]
        benchmark_prompt = benchmark_lookup[top["benchmark_id"]]
        local_review = reviewer.review(normalized_prompt, benchmark_prompt, float(top["score"]))
        ngram = ngram_predictions[item["sample_id"]]
        is_candidate = bool(ngram["flagged"] or float(top["score"]) >= candidate_threshold)
        effective_review = local_review
        review_backend = "local_calibrated_verifier"
        if is_candidate and deepseek_reviewer is not None:
            api_review = deepseek_reviewer.review(normalized_prompt, benchmark_prompt)
            if api_review is not None:
                effective_review = api_review
                review_backend = "deepseek"
                deepseek_calls += 1
            else:
                deepseek_fallbacks += 1
        semantic_flagged = is_candidate and effective_review["verdict"] == "equivalent"
        final_flagged = bool(semantic_flagged)
        predictions.append(
            {
                "sample_id": item["sample_id"],
                "ngram": ngram,
                "retrieval": {
                    "top_k": [{"benchmark_id": candidate["benchmark_id"], "score": round(float(candidate["score"]), 8)} for candidate in candidates],
                    "candidate": is_candidate,
                },
                "local_review": local_review,
                "review_backend": review_backend,
                "effective_review": effective_review,
                "semantic_flagged": semantic_flagged,
                "final_flagged": final_flagged,
            }
        )

    if deepseek_reviewer is not None:
        deepseek_reviewer.close()
    alert_rate = sum(int(item["ngram"]["flagged"]) for item in predictions) / len(predictions)
    run_dir = evidence_dir / "runs" / args.run_label
    prediction_path = run_dir / "predictions.jsonl"
    write_jsonl(prediction_path, predictions)
    metrics = {
        "status": "completed",
        "run_label": args.run_label,
        "normalizer_version": NORMALIZER_VERSION,
        "model_name": config["model_name"],
        "model_revision": config["model_revision"],
        "model_files": {
            "model_optimized.onnx_sha256": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
            "tokenizer.json_sha256": "ffb28886478b9b17a8c06f4fe6741b970d5dd3de13330ccc3b9f686df8a0545a",
            "config.json_sha256": "ed75703b2a0b8f7484cd8cf06808965a9bccd3799905f8b56d4fcf3f4b5315e0",
        },
        "input_records": len(blind),
        "benchmark_records": len(benchmarks),
        "library_alert": {
            "threshold": float(config["ngram"]["library_alert_rate"]),
            "rate": alert_rate,
            "triggered": alert_rate >= float(config["ngram"]["library_alert_rate"]),
        },
        "embedding_cache": cache_stats,
        "elapsed_review_seconds": round(time.perf_counter() - started, 6),
        "deepseek_api_called": deepseek_calls > 0,
        "deepseek_review_count": deepseek_calls,
        "deepseek_local_fallback_count": deepseek_fallbacks,
        "prediction_path": str(prediction_path.relative_to(REPO_ROOT)),
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
