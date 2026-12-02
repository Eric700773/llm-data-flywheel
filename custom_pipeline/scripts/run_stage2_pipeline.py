#!/usr/bin/env python3
"""Run the Stage 2 text-only recipe with or without upstream batch fusion."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import re
import sys
import threading
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import psutil
import yaml
from datasets import Dataset, disable_caching


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECIPE = REPO_ROOT / "configs" / "stage2_text_governance.yaml"
EVIDENCE_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2"
EXPECTED_STAGE_OPERATORS = {
    "level_1_basic_cleaning": (
        "whitespace_normalization_mapper",
        "punctuation_normalization_mapper",
        "text_length_filter",
        "alphanumeric_filter",
        "character_repetition_filter",
    ),
    "level_2_deduplication": (
        "document_deduplicator",
        "document_minhash_deduplicator",
    ),
    "level_3_ngram_decontamination": ("benchmark_contamination_filter",),
}


class RssSampler:
    """Sample aggregate RSS for this process and its worker descendants."""

    def __init__(self, interval_seconds: float = 0.02):
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.baseline_bytes = self._sample()
        self.peak_bytes = self.baseline_bytes
        self.sample_count = 1

    def _sample(self) -> int:
        total = 0
        processes = [self.process]
        try:
            processes.extend(self.process.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        seen = set()
        for process in processes:
            if process.pid in seen:
                continue
            seen.add(process.pid)
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    def _run(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            self.peak_bytes = max(self.peak_bytes, self._sample())
            self.sample_count += 1

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join()
        self.peak_bytes = max(self.peak_bytes, self._sample())
        self.sample_count += 1

    def summary(self) -> dict[str, float | int]:
        mib = 1024 * 1024
        return {
            "baseline_rss_mb": round(self.baseline_bytes / mib, 3),
            "peak_rss_mb": round(self.peak_bytes / mib, 3),
            "peak_rss_delta_mb": round((self.peak_bytes - self.baseline_bytes) / mib, 3),
            "rss_sample_count": self.sample_count,
            "rss_sample_interval_seconds": self.interval_seconds,
        }


def install_text_only_core_namespace() -> None:
    """Expose core submodules without executing the Ray-importing core facade."""
    import data_juicer

    core_path = REPO_ROOT / "data_juicer" / "core"
    core_module = types.ModuleType("data_juicer.core")
    core_module.__file__ = str(core_path / "__init__.py")
    core_module.__package__ = "data_juicer.core"
    core_module.__path__ = [str(core_path)]
    core_module.__spec__ = importlib.machinery.ModuleSpec(
        "data_juicer.core", loader=None, is_package=True
    )
    core_module.__spec__.submodule_search_locations = [str(core_path)]
    sys.modules["data_juicer.core"] = core_module
    data_juicer.core = core_module


def resolve_repo_path(raw_path: str) -> Path:
    path = (REPO_ROOT / raw_path).resolve()
    path.relative_to(REPO_ROOT)
    return path


def stage_names(stage: list[dict[str, Any]]) -> tuple[str, ...]:
    if not all(isinstance(item, dict) and len(item) == 1 for item in stage):
        raise ValueError("Each stage entry must contain exactly one operator")
    return tuple(next(iter(item)) for item in stage)


def load_recipe(path: Path) -> dict[str, Any]:
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict):
        raise ValueError("Recipe root must be a mapping")
    if recipe.get("executor_type", "default") != "default":
        raise ValueError("Stage 2 text-only runner supports only executor_type=default")
    stages = recipe.get("stages")
    if not isinstance(stages, dict) or tuple(stages) != tuple(EXPECTED_STAGE_OPERATORS):
        raise ValueError(f"Recipe stages must be {tuple(EXPECTED_STAGE_OPERATORS)}")
    for stage_name, expected in EXPECTED_STAGE_OPERATORS.items():
        actual = stage_names(stages[stage_name])
        if actual != expected:
            raise ValueError(f"Stage {stage_name} operators must be {expected}, got {actual}")
    return recipe


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, dataset: Dataset) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for item in dataset:
            output.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")


def category_counts(dataset: Dataset) -> dict[str, int]:
    return dict(sorted(Counter(dataset["injection_type"]).items()))


def make_operator(name: str, parameters: dict[str, Any], runtime: dict[str, Any]):
    operator_types = runtime["operator_types"]
    kwargs = dict(parameters or {})
    if name == "benchmark_contamination_filter":
        kwargs["benchmark_path"] = runtime["benchmark_path"]
    kwargs.update(
        {
            "batch_size": runtime["batch_size"],
            "auto_op_parallelism": False,
            "num_proc": runtime["num_proc"],
        }
    )
    return operator_types[name](**kwargs)


def run_operator(dataset: Dataset, operator, metrics: list[dict[str, Any]], label: str) -> Dataset:
    before = len(dataset)
    started = time.perf_counter()
    result = operator.run(dataset)
    elapsed = time.perf_counter() - started
    metrics.append(
        {
            "stage": label,
            "operator": operator._name,
            "input_records": before,
            "output_records": len(result),
            "removed_records": before - len(result),
            "elapsed_seconds": round(elapsed, 6),
            "throughput_input_records_per_second": round(before / elapsed, 3),
        }
    )
    return result


def run_fused_operator(
    dataset: Dataset,
    operator,
    metrics: list[dict[str, Any]],
    label: str,
    *,
    batch_size: int,
    num_proc: int | None,
) -> Dataset:
    """Adapt datasets.LazyBatch, then call the upstream fused implementation."""
    from data_juicer.core.data import NestedDataset

    prepared = dataset
    if not isinstance(prepared, NestedDataset):
        prepared = NestedDataset(prepared)

    def process_lazy_batch(batch):
        return operator.process_batched(dict(batch))

    before = len(prepared)
    started = time.perf_counter()
    result = NestedDataset(
        prepared.map(
            process_lazy_batch,
            batched=True,
            batch_size=batch_size,
            num_proc=num_proc,
            desc=operator._name + "_process",
        )
    )
    elapsed = time.perf_counter() - started
    metrics.append(
        {
            "stage": label,
            "operator": operator._name,
            "input_records": before,
            "output_records": len(result),
            "removed_records": before - len(result),
            "elapsed_seconds": round(elapsed, 6),
            "throughput_input_records_per_second": round(before / elapsed, 3),
            "lazy_batch_adapter": "dict(batch)",
            "upstream_method": "FusedSequentialBatchOp.process_batched",
        }
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_RECIPE.relative_to(REPO_ROOT)))
    parser.add_argument("--mode", choices=("unfused", "fused"), required=True)
    parser.add_argument("--run-label", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.run_label):
        raise ValueError("run-label may contain only letters, digits, dot, underscore, and hyphen")

    sys.path.insert(0, str(REPO_ROOT))
    install_text_only_core_namespace()
    disable_caching()

    import data_juicer
    import data_juicer.ops.base_op as base_op
    from data_juicer.ops.deduplicator.document_deduplicator import DocumentDeduplicator
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
        DocumentMinhashDeduplicator,
    )
    from data_juicer.ops.filter.alphanumeric_filter import AlphanumericFilter
    from data_juicer.ops.filter.benchmark_contamination_filter import (
        BenchmarkContaminationFilter,
    )
    from data_juicer.ops.filter.character_repetition_filter import (
        CharacterRepetitionFilter,
    )
    from data_juicer.ops.filter.text_length_filter import TextLengthFilter
    from data_juicer.ops.fused_sequential_batch_op import FusedSequentialBatchOp
    from data_juicer.ops.mapper.punctuation_normalization_mapper import (
        PunctuationNormalizationMapper,
    )
    from data_juicer.ops.mapper.whitespace_normalization_mapper import (
        WhitespaceNormalizationMapper,
    )

    # These CPU-only operators create no models. Upstream free_models() still
    # dereferences torch.cuda unconditionally, which would install PyTorch.
    base_op.free_models = lambda: None

    recipe_path = resolve_repo_path(args.config)
    recipe = load_recipe(recipe_path)
    input_path = resolve_repo_path(recipe["dataset_path"])
    benchmark_path = resolve_repo_path(recipe["benchmark_path"])
    output_path = resolve_repo_path(recipe["export_path"])
    configured_np = int(recipe.get("np", 1))
    worker_num_proc = None if configured_np == 1 else configured_np
    batch_size = int(recipe.get("batch_size", 1000))
    runtime = {
        "benchmark_path": str(benchmark_path),
        "batch_size": batch_size,
        "num_proc": worker_num_proc,
        "operator_types": {
            "whitespace_normalization_mapper": WhitespaceNormalizationMapper,
            "punctuation_normalization_mapper": PunctuationNormalizationMapper,
            "text_length_filter": TextLengthFilter,
            "alphanumeric_filter": AlphanumericFilter,
            "character_repetition_filter": CharacterRepetitionFilter,
            "document_deduplicator": DocumentDeduplicator,
            "document_minhash_deduplicator": DocumentMinhashDeduplicator,
            "benchmark_contamination_filter": BenchmarkContaminationFilter,
        },
    }

    sampler = RssSampler()
    sampler.start()
    total_started = time.perf_counter()
    records = load_records(input_path)
    dataset = Dataset.from_list(records)
    input_count = len(dataset)
    input_categories = category_counts(dataset)
    operator_metrics: list[dict[str, Any]] = []
    funnel = [{"checkpoint": "input", "records": input_count, "categories": input_categories}]

    level_1_specs = recipe["stages"]["level_1_basic_cleaning"]
    level_1_ops = [make_operator(*next(iter(spec.items())), runtime) for spec in level_1_specs]
    level_1_started = time.perf_counter()
    if args.mode == "fused":
        fused = FusedSequentialBatchOp(
            fused_ops=level_1_ops,
            group_name="stage2-level-1-text-prefix",
            accelerator="cpu",
            batch_size=batch_size,
            auto_op_parallelism=False,
            num_proc=worker_num_proc,
        )
        dataset = run_fused_operator(
            dataset,
            fused,
            operator_metrics,
            "level_1_basic_cleaning",
            batch_size=batch_size,
            num_proc=worker_num_proc,
        )
    else:
        for operator in level_1_ops:
            dataset = run_operator(dataset, operator, operator_metrics, "level_1_basic_cleaning")
    level_1_elapsed = time.perf_counter() - level_1_started
    funnel.append(
        {
            "checkpoint": "after_level_1_basic_cleaning",
            "records": len(dataset),
            "categories": category_counts(dataset),
        }
    )

    level_2_specs = recipe["stages"]["level_2_deduplication"]
    for index, spec in enumerate(level_2_specs):
        operator = make_operator(*next(iter(spec.items())), runtime)
        dataset = run_operator(dataset, operator, operator_metrics, "level_2_deduplication")
        checkpoint = "after_exact_deduplication" if index == 0 else "after_minhash_deduplication"
        funnel.append(
            {
                "checkpoint": checkpoint,
                "records": len(dataset),
                "categories": category_counts(dataset),
            }
        )

    level_3_spec = recipe["stages"]["level_3_ngram_decontamination"][0]
    operator = make_operator(*next(iter(level_3_spec.items())), runtime)
    dataset = run_operator(dataset, operator, operator_metrics, "level_3_ngram_decontamination")
    funnel.append(
        {
            "checkpoint": "after_level_3_ngram_decontamination",
            "records": len(dataset),
            "categories": category_counts(dataset),
        }
    )

    internal_columns = [name for name in dataset.column_names if name.startswith("__dj__")]
    if internal_columns:
        dataset = dataset.remove_columns(internal_columns)
    write_jsonl(output_path, dataset)
    total_elapsed = time.perf_counter() - total_started
    sampler.stop()

    metrics = {
        "status": "completed",
        "mode": args.mode,
        "run_label": args.run_label,
        "engine": "data_juicer_text_only_ops",
        "upstream_version": data_juicer.__version__,
        "recipe": str(recipe_path.relative_to(REPO_ROOT)),
        "input": {
            "path": str(input_path.relative_to(REPO_ROOT)),
            "records": input_count,
            "sha256": sha256(input_path),
        },
        "output": {
            "path": str(output_path.relative_to(REPO_ROOT)),
            "records": len(dataset),
            "sha256": sha256(output_path),
        },
        "timing": {
            "end_to_end_seconds": round(total_elapsed, 6),
            "end_to_end_input_records_per_second": round(input_count / total_elapsed, 3),
            "level_1_seconds": round(level_1_elapsed, 6),
            "level_1_input_records_per_second": round(input_count / level_1_elapsed, 3),
        },
        "memory": sampler.summary(),
        "funnel": funnel,
        "operators": operator_metrics,
        "fusion": {
            "requested": args.mode == "fused",
            "used_upstream_fused_sequential_batch_op": args.mode == "fused",
            "fused_scope": "level_1_basic_cleaning" if args.mode == "fused" else None,
            "fused_operator_count": len(level_1_ops) if args.mode == "fused" else 0,
            "dataset_level_suffix_fused": False,
        },
        "execution": {
            "configured_np": configured_np,
            "datasets_num_proc": worker_num_proc,
            "single_main_process": worker_num_proc is None,
        },
        "excluded_backends": ["ray", "spark", "torch"],
    }
    runs_dir = EVIDENCE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = runs_dir / f"{args.run_label}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
