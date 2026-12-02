#!/usr/bin/env python3
"""Benchmark Stage 2 fused and unfused modes in fresh processes."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "custom_pipeline" / "scripts" / "run_stage2_pipeline.py"
EVIDENCE_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-warmup", action="store_true")
    return parser.parse_args()


def run_once(mode: str, label: str) -> dict[str, Any]:
    command = [
        sys.executable,
        str(RUNNER.relative_to(REPO_ROOT)),
        "--mode",
        mode,
        "--run-label",
        label,
    ]
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = "0"
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=environment,
        check=True,
        text=True,
        capture_output=True,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Run {label} produced no JSON output")
    result = json.loads(lines[-1])
    if result.get("status") != "completed":
        raise RuntimeError(f"Run {label} did not complete: {result}")
    return result


def medians(results: list[dict[str, Any]]) -> dict[str, float]:
    paths = {
        "end_to_end_seconds": ("timing", "end_to_end_seconds"),
        "end_to_end_input_records_per_second": (
            "timing",
            "end_to_end_input_records_per_second",
        ),
        "level_1_seconds": ("timing", "level_1_seconds"),
        "level_1_input_records_per_second": (
            "timing",
            "level_1_input_records_per_second",
        ),
        "peak_rss_mb": ("memory", "peak_rss_mb"),
        "peak_rss_delta_mb": ("memory", "peak_rss_delta_mb"),
    }
    aggregated = {}
    for name, path in paths.items():
        values = [float(result[path[0]][path[1]]) for result in results]
        aggregated[name] = round(statistics.median(values), 6)
    return aggregated


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")

    warmups = []
    if not args.skip_warmup:
        for mode in ("unfused", "fused"):
            warmups.append(run_once(mode, f"warmup-{mode}"))

    measured: list[dict[str, Any]] = []
    execution_order = []
    for repeat in range(args.repeats):
        modes = ("unfused", "fused") if repeat % 2 == 0 else ("fused", "unfused")
        for mode in modes:
            label = f"measured-{repeat + 1:02d}-{mode}"
            execution_order.append(label)
            measured.append(run_once(mode, label))

    by_mode = {
        mode: [result for result in measured if result["mode"] == mode]
        for mode in ("unfused", "fused")
    }
    summary_by_mode = {mode: medians(results) for mode, results in by_mode.items()}
    unfused = summary_by_mode["unfused"]
    fused = summary_by_mode["fused"]
    all_hashes = sorted({result["output"]["sha256"] for result in measured})
    all_counts = sorted({result["output"]["records"] for result in measured})

    summary = {
        "status": "passed" if len(all_hashes) == 1 and len(all_counts) == 1 else "failed",
        "repeats_per_mode": args.repeats,
        "warmup_per_mode": 0 if args.skip_warmup else 1,
        "execution_order": execution_order,
        "median_by_mode": summary_by_mode,
        "comparison": {
            "end_to_end_speedup_unfused_over_fused": round(
                unfused["end_to_end_seconds"] / fused["end_to_end_seconds"], 6
            ),
            "level_1_speedup_unfused_over_fused": round(
                unfused["level_1_seconds"] / fused["level_1_seconds"], 6
            ),
            "fused_minus_unfused_peak_rss_mb": round(
                fused["peak_rss_mb"] - unfused["peak_rss_mb"], 6
            ),
            "fused_minus_unfused_peak_rss_delta_mb": round(
                fused["peak_rss_delta_mb"] - unfused["peak_rss_delta_mb"], 6
            ),
        },
        "determinism": {
            "output_hashes": all_hashes,
            "output_record_counts": all_counts,
            "identical_across_measured_runs": len(all_hashes) == 1 and len(all_counts) == 1,
        },
        "measured_run_labels": [result["run_label"] for result in measured],
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EVIDENCE_DIR / "fusion_benchmark.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
