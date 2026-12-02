#!/usr/bin/env python3
"""Run physically isolated A/B/C NF4 QLoRA jobs through project one's Worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage5_l4" / "datasets"
EVIDENCE_DIR = REPO_ROOT / "custom_pipeline" / "evidence" / "stage5_l4" / "training"
WORKER_URL = "http://127.0.0.1:8011"


def request(path: str, payload: dict, timeout: int = 28800):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        WORKER_URL + path,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanitize_report(group: str, response: dict, dataset_path: Path):
    return {
        "status": response["status"],
        "mock": response["mock"],
        "group": group,
        "dataset": {
            "path": str(dataset_path.relative_to(REPO_ROOT)),
            "sha256": sha256(dataset_path),
        },
        "samples": response["samples"],
        "epochs": response["epochs"],
        "optimizer_steps": response["optimizer_steps"],
        "loss_first": response["loss_first"],
        "loss_last": response["loss_last"],
        "loss_mean": response["loss_mean"],
        "rank": response["rank"],
        "max_length": response["max_length"],
        "learning_rate": response["learning_rate"],
        "peak_gpu_memory_bytes": response["peak_gpu_memory_bytes"],
        "elapsed_seconds": response["elapsed_seconds"],
        "adapter_model_bytes": response["adapter_model_bytes"],
        "gpu": response["gpu"],
        "quantization": {
            "load_in_4bit": True,
            "type": "nf4",
            "double_quant": True,
            "compute_dtype": "bfloat16",
        },
        "seed": 42,
        "adapter_logical_key": f"l4-{group.lower()}-adapter",
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", choices=["A", "B", "C"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wsl-repo", required=True)
    parser.add_argument("--wsl-output-root", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    request("/release", {}, timeout=120)
    reports = []
    for group in args.groups:
        dataset_path = DATA_DIR / f"group_{group}.jsonl"
        if args.smoke:
            rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            smoke_row = max(rows, key=lambda row: len(json.dumps(row, ensure_ascii=False)))
            smoke_path = DATA_DIR / "group_smoke.jsonl"
            smoke_path.write_text(json.dumps(smoke_row, ensure_ascii=True, sort_keys=True) + "\n", encoding="utf-8")
            dataset_path = smoke_path
            wsl_dataset = f"{args.wsl_repo.rstrip('/')}/custom_pipeline/evidence/stage5_l4/datasets/group_smoke.jsonl"
        else:
            wsl_dataset = f"{args.wsl_repo.rstrip('/')}/custom_pipeline/evidence/stage5_l4/datasets/group_{group}.jsonl"
        suffix = "-smoke" if args.smoke else ""
        wsl_output = f"{args.wsl_output_root.rstrip('/')}/group-{group.lower()}{suffix}"
        payload = {
            "dataset_path": wsl_dataset,
            "output_dir": wsl_output,
            "epochs": 1,
            "rank": 8,
            "max_length": 576,
            "learning_rate": 2e-4,
        }
        response = request("/qlora-train", payload)
        report = sanitize_report(group, response, dataset_path)
        report_path = EVIDENCE_DIR / f"group_{group}{suffix}.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        reports.append(report)
    print(json.dumps(reports, sort_keys=True))


if __name__ == "__main__":
    main()
