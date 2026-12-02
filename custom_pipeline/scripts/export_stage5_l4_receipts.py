#!/usr/bin/env python3
"""Export validated native-WSL L4 receipts without touching historical artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


BLOCKED_CONTENT = re.compile(r"(?i)(/mnt/[a-z]/|/home/[a-z0-9_-]+|[a-z]:\\|sk-[a-z0-9_-]{16,})")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.destination.exists():
        raise FileExistsError("Export destination must be new; existing evidence is never overwritten")
    sources = []
    for group in ("A", "B", "C"):
        for filename in ("run_manifest.json", "summary.json", "static_items.json", "dynamic_items.json", "gsm8k_gate_items.json"):
            sources.append((args.evaluation_root / f"group_{group}" / filename, Path(f"group_{group}") / filename))
    sources.append((args.evaluation_root / "experiment_validity.json", Path("experiment_validity.json")))
    for run in ("run-01", "run-02"):
        for filename in ("comparison.json", "L4_REPORT.md"):
            sources.append((args.comparison_root / run / filename, Path("comparison") / run / filename))
    for source, _ in sources:
        source.read_text(encoding="utf-8")
    checks = {}
    for filename in ("comparison.json", "L4_REPORT.md"):
        checks[f"{filename}_dual_run_sha256_identical"] = digest(args.comparison_root / "run-01" / filename) == digest(args.comparison_root / "run-02" / filename)
    if not all(checks.values()):
        raise ValueError("Comparison dual-run hashes differ")
    receipts = {}
    for source, relative in sources:
        target = args.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        original = source.read_text(encoding="utf-8")
        def redact(value):
            if isinstance(value, dict):
                return {key: redact(item) for key, item in value.items()}
            if isinstance(value, list):
                return [redact(item) for item in value]
            if not isinstance(value, str):
                return value
            value = re.sub(r"(?i)(?:/mnt/[a-z]/|/home/)[^\s\"'<>]*", "[PATH_REDACTED]", value)
            value = re.sub(r"(?i)[a-z]:\\[^\s\"'<>]*", "[PATH_REDACTED]", value)
            value = re.sub(r"sk-[A-Za-z0-9_-]{16,}", "[SECRET_REDACTED]", value)
            if BLOCKED_CONTENT.search(value):
                raise ValueError(f"Unredacted value in {relative.as_posix()}")
            return value
        if source.suffix == '.json':
            decoded = json.loads(original)
            redacted = redact(decoded)
            sanitized = original if decoded == redacted else json.dumps(redacted, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
        else:
            sanitized = redact(original)
        target.write_text(sanitized, encoding="utf-8", newline="\n")
        receipts[relative.as_posix()] = {"source_sha256": digest(source), "export_sha256": digest(target), "redacted": original != sanitized}
    report = {
        "status": "export_verified",
        "checks": checks,
        "scope": "30 exposed static probes, 30 entity/distractor variants and 10 GSM8K gate items per adapter",
        "strict_blueprint_scientific_acceptance": False,
        "reason": "Preserved engineering comparison; no common clean static holdout, unequal supervised token budgets, no full L2 treatment, no independent unseen set or full GSM8K rerun.",
        "file_sha256": receipts,
    }
    (args.destination / "export_verification.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "files": len(receipts), "checks": checks}, sort_keys=True))


if __name__ == "__main__":
    main()
