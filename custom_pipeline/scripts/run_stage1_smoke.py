#!/usr/bin/env python3
"""Run the Stage 1 YAML recipe without importing Data-Juicer's Ray facade."""

from __future__ import annotations

import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset


REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "configs" / "stage1_smoke.yaml"
METRICS_PATH = REPO_ROOT / "custom_pipeline" / "evidence" / "stage1_engine_metrics.json"
ALLOWED_OPERATORS = ("text_length_filter", "document_deduplicator")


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


def load_recipe(path: Path) -> dict[str, Any]:
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict):
        raise ValueError("Recipe root must be a mapping")
    if recipe.get("executor_type", "default") != "default":
        raise ValueError("Stage 1 runner supports only executor_type=default")

    process = recipe.get("process")
    if not isinstance(process, list) or len(process) != len(ALLOWED_OPERATORS):
        raise ValueError("Stage 1 recipe must contain exactly two operators")
    names = tuple(next(iter(item)) for item in process if isinstance(item, dict) and len(item) == 1)
    if names != ALLOWED_OPERATORS:
        raise ValueError(f"Operator order must be {ALLOWED_OPERATORS}, got {names}")
    return recipe


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True) + "\n")


def main() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    install_text_only_core_namespace()

    import data_juicer
    import data_juicer.ops.base_op as base_op
    from data_juicer.ops.deduplicator.document_deduplicator import (
        DocumentDeduplicator,
    )
    from data_juicer.ops.filter.text_length_filter import TextLengthFilter

    # These CPU-only operators create no models; upstream free_models() still
    # dereferences torch.cuda unconditionally and would auto-install PyTorch.
    base_op.free_models = lambda: None

    recipe = load_recipe(RECIPE_PATH)
    input_path = resolve_repo_path(recipe["dataset_path"])
    output_path = resolve_repo_path(recipe["export_path"])
    records = load_records(input_path)
    dataset = Dataset.from_list(records)
    operator_types = {
        "text_length_filter": TextLengthFilter,
        "document_deduplicator": DocumentDeduplicator,
    }

    operator_metrics = []
    started_at = time.perf_counter()
    for operator_config in recipe["process"]:
        name, parameters = next(iter(operator_config.items()))
        parameters = parameters or {}
        operator = operator_types[name](
            **parameters,
            auto_op_parallelism=False,
            num_proc=recipe.get("np", 1),
        )
        before = len(dataset)
        op_started_at = time.perf_counter()
        dataset = operator.run(dataset)
        operator_metrics.append(
            {
                "operator": name,
                "input_records": before,
                "output_records": len(dataset),
                "elapsed_seconds": round(time.perf_counter() - op_started_at, 6),
            }
        )

    internal_columns = [name for name in dataset.column_names if name.startswith("__dj__")]
    if internal_columns:
        dataset = dataset.remove_columns(internal_columns)
    write_jsonl(output_path, dataset.to_list())

    metrics = {
        "status": "completed",
        "engine": "data_juicer_text_only_ops",
        "upstream_version": data_juicer.__version__,
        "recipe": str(RECIPE_PATH.relative_to(REPO_ROOT)),
        "input_records": len(records),
        "output_records": len(dataset),
        "elapsed_seconds": round(time.perf_counter() - started_at, 6),
        "operators": operator_metrics,
        "excluded_backends": ["ray", "spark"],
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
