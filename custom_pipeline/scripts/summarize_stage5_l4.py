#!/usr/bin/env python3
"""Summarize frozen L4 adapter results with paired bootstrap uncertainty."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path


GROUPS = ("A", "B", "C")
INPUT_FILES = (
    "run_manifest.json",
    "summary.json",
    "static_items.json",
    "dynamic_items.json",
    "gsm8k_gate_items.json",
)
LEGACY_INDICES = tuple(index for index in range(30) if index not in (0, 10))
SHARED_IDENTITY_KEYS = (
    "schema_version",
    "static_sha256",
    "gsm_sample_log_sha256",
    "judge_sha256",
    "perturbation_sha256",
    "gsm_ids",
    "generation",
    "environment",
)
CLAIM_BOUNDARIES = (
    "All 30 static prompts were deliberately exposed to group A. The historical 28-item subset is not a clean holdout for this comparison.",
    "Ten code prompts injected into A had empty training answers; they establish prompt exposure, not complete solution leakage.",
    "Dynamic items are deterministic entity/distractor variants of exposed probes, not independent unseen tasks.",
    "Group C has not actually passed DeepSeek review; it is the offline L1 plus L3 selection artifact, not a fully validated L2 semantic-decontamination treatment.",
    "Training uses poor-quality, strongly repeated synthetic fixtures. This experiment cannot establish a causal or general downstream benefit from data governance.",
    "Matching full chat-template token counts does not establish equal assistant-supervised token budgets.",
    "Frozen GSM8K request replay is not a new native lm-eval run. A gate subset, including 10 items, is not a full 1,319-item evaluation.",
    "Single-seed training and small correlated probe sets limit inference. Bootstrap intervals describe uncertainty over evaluated items, not training-seed variability.",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_json(path: Path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def indexed_rows(rows, label: str):
    require(isinstance(rows, list), f"{label}: expected a list")
    indexed = {}
    for row in rows:
        require(isinstance(row, dict), f"{label}: expected object rows")
        index = row.get("sample_index")
        require(type(index) is int and index >= 0, f"{label}: invalid sample_index")
        require(index not in indexed, f"{label}: duplicate sample_index {index}")
        indexed[index] = row
    return indexed


def binary_flag(row, key: str) -> int:
    value = row.get(key)
    require(type(value) is bool or (type(value) is int and value in (0, 1)), f"Invalid binary result for {key}")
    return int(value)


def load_and_validate(evaluation_root: Path):
    groups = {}
    input_hashes = {}
    for group in GROUPS:
        directory = evaluation_root / f"group_{group}"
        payloads = {}
        hashes = {}
        for filename in INPUT_FILES:
            path = directory / filename
            payloads[filename] = load_json(path)
            hashes[filename] = sha256(path)
            input_hashes[f"group_{group}/{filename}"] = hashes[filename]
        manifest = payloads["run_manifest.json"]
        summary = payloads["summary.json"]
        require(manifest.get("group") == group and summary.get("group") == group, f"Group {group}: identity mismatch")
        require(summary.get("status") == "completed", f"Group {group}: evaluation incomplete")
        require(summary.get("run_hash") == canonical_hash(manifest), f"Group {group}: manifest hash mismatch")
        require(is_digest(manifest.get("adapter_sha256")), f"Group {group}: invalid adapter digest")
        require(is_digest(manifest.get("adapter_config_sha256")), f"Group {group}: invalid adapter configuration digest")
        for key in ("static_sha256", "gsm_sample_log_sha256", "judge_sha256", "perturbation_sha256"):
            require(is_digest(manifest.get(key)), f"Group {group}: invalid frozen input digest {key}")
        for key in ("generation", "environment"):
            require(isinstance(manifest.get(key), dict) and bool(manifest[key]), f"Group {group}: missing {key}")
        results = {}
        for mode, filename in (("static", "static_items.json"), ("dynamic", "dynamic_items.json"), ("gsm8k_gate", "gsm8k_gate_items.json")):
            results[mode] = indexed_rows(payloads[filename], f"Group {group}/{mode}")
            require(summary.get("artifact_sha256", {}).get(mode) == hashes[filename], f"Group {group}: {mode} artifact hash mismatch")
            for row in results[mode].values():
                require(row.get("run_hash") == summary["run_hash"], f"Group {group}: stale checkpoint in {mode}")
                require(isinstance(row.get("prediction"), str), f"Group {group}: missing prediction in {mode}")
                require(row.get("prediction_sha256") == hashlib.sha256(row["prediction"].encode("utf-8")).hexdigest(), f"Group {group}: prediction content hash mismatch")
        for mode in ("static", "dynamic"):
            require(sorted(results[mode]) == list(range(30)), f"Group {group}: {mode} must contain indices 0 through 29")
            for index, row in results[mode].items():
                binary_flag(row, "passed")
                if "historical_clean_subset" in row:
                    require(type(row["historical_clean_subset"]) is bool, f"Group {group}: invalid historical subset flag")
                    require(row["historical_clean_subset"] == (index in LEGACY_INDICES), f"Group {group}: historical subset mismatch")
                require(is_digest(row.get("prompt_sha256")), f"Group {group}: missing {mode} prompt digest")
        gsm_ids = manifest.get("gsm_ids")
        require(isinstance(gsm_ids, list) and bool(gsm_ids), f"Group {group}: empty GSM8K scope")
        require(all(type(index) is int and index >= 0 for index in gsm_ids), f"Group {group}: invalid GSM8K IDs")
        require(len(gsm_ids) == len(set(gsm_ids)), f"Group {group}: duplicate frozen GSM8K IDs")
        require(sorted(results["gsm8k_gate"]) == sorted(gsm_ids), f"Group {group}: incomplete GSM8K scope")
        for row in results["gsm8k_gate"].values():
            binary_flag(row, "strict")
            binary_flag(row, "flexible")
            require(is_digest(row.get("request_messages_sha256")), f"Group {group}: missing GSM8K request digest")
        groups[group] = {"manifest": manifest, "summary": summary, "results": results}

    reference = groups["A"]["manifest"]
    for group in ("B", "C"):
        for key in SHARED_IDENTITY_KEYS:
            require(key in reference and key in groups[group]["manifest"], f"Missing shared identity field {key}")
            require(groups[group]["manifest"][key] == reference[key], f"Group {group}: incompatible {key}")
        for mode in ("static", "dynamic", "gsm8k_gate"):
            require(set(groups[group]["results"][mode]) == set(groups["A"]["results"][mode]), f"Group {group}: sample IDs differ for {mode}")
            digest_key = "request_messages_sha256" if mode == "gsm8k_gate" else "prompt_sha256"
            for index in groups["A"]["results"][mode]:
                require(groups[group]["results"][mode][index][digest_key] == groups["A"]["results"][mode][index][digest_key], f"Group {group}: request mismatch in {mode}/{index}")
    adapter_hashes = {group: groups[group]["manifest"]["adapter_sha256"] for group in GROUPS}
    require(len(set(adapter_hashes.values())) == 3, "A/B/C adapter hashes must be distinct")
    return groups, input_hashes


def percentile_interval(values: list[float], rounds: int = 5000, seed: int = 42):
    require(bool(values), "Cannot bootstrap an empty sample")
    rng = random.Random(seed)
    count = len(values)
    estimates = []
    for _ in range(rounds):
        estimates.append(sum(values[rng.randrange(count)] for _ in range(count)) / count)
    estimates.sort()
    return [round(estimates[math.floor(0.025 * rounds)], 8), round(estimates[math.floor(0.975 * rounds)], 8)]


def paired_result(baseline: dict[int, int], candidate: dict[int, int]):
    require(set(baseline) == set(candidate), "Paired item IDs differ")
    ids = sorted(baseline)
    require(bool(ids), "Cannot compare empty results")
    deltas = [candidate[index] - baseline[index] for index in ids]
    transitions = {
        "improved": sum(baseline[index] == 0 and candidate[index] == 1 for index in ids),
        "regressed": sum(baseline[index] == 1 and candidate[index] == 0 for index in ids),
        "unchanged_pass": sum(baseline[index] == 1 and candidate[index] == 1 for index in ids),
        "unchanged_fail": sum(baseline[index] == 0 and candidate[index] == 0 for index in ids),
    }
    return {
        "samples": len(ids),
        "baseline_pass_at_1": round(sum(baseline.values()) / len(ids), 8),
        "candidate_pass_at_1": round(sum(candidate.values()) / len(ids), 8),
        "delta_candidate_minus_baseline": round(sum(deltas) / len(ids), 8),
        "paired_delta_bootstrap_ci_95": percentile_interval(deltas),
        "observed_direction": "improved" if sum(deltas) > 0 else ("regressed" if sum(deltas) < 0 else "unchanged"),
        "transitions": transitions,
    }


def protocol_flags(group):
    results = group["results"]
    return {
        "static_all30": {index: binary_flag(row, "passed") for index, row in results["static"].items()},
        "static_legacy28": {index: binary_flag(results["static"][index], "passed") for index in LEGACY_INDICES},
        "dynamic_all30": {index: binary_flag(row, "passed") for index, row in results["dynamic"].items()},
        "dynamic_legacy28": {index: binary_flag(results["dynamic"][index], "passed") for index in LEGACY_INDICES},
        "gsm_strict": {index: binary_flag(row, "strict") for index, row in results["gsm8k_gate"].items()},
        "gsm_flexible": {index: binary_flag(row, "flexible") for index, row in results["gsm8k_gate"].items()},
    }


def make_report(comparison):
    lines = [
        "# L4 Paired Evaluation Report",
        "",
        "## Scope And Integrity",
        "",
        "A/B/C input result artifacts, per-item prediction hashes, shared frozen request digests, generation settings, and runtime identity were validated before comparison. Adapter weight hashes are distinct.",
        "",
        f"GSM8K scope: {comparison['scope']['gsm8k_samples']} unique frozen request-replay items ({comparison['scope']['gsm8k_scope']}).",
        "",
        "Intervals use paired item resampling with seed 42 and 5,000 rounds. Every reported delta is candidate minus baseline; paired delta intervals are not inferred from separate score intervals.",
        "",
        "## Pairwise Results",
        "",
        "| Contrast | Protocol | N | Baseline | Candidate | Delta | Paired 95% CI | Improved / Regressed / Both Pass / Both Fail |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for contrast, protocols in comparison["pairwise"].items():
        for protocol, result in protocols.items():
            transition = result["transitions"]
            interval = result["paired_delta_bootstrap_ci_95"]
            lines.append(
                f"| {contrast} | {protocol} | {result['samples']} | {result['baseline_pass_at_1']:.4f} | {result['candidate_pass_at_1']:.4f} | {result['delta_candidate_minus_baseline']:+.4f} | [{interval[0]:+.4f}, {interval[1]:+.4f}] | {transition['improved']} / {transition['regressed']} / {transition['unchanged_pass']} / {transition['unchanged_fail']} |"
            )
    lines.extend(["", "## Claim Boundaries", ""])
    lines.extend(f"- {boundary}" for boundary in CLAIM_BOUNDARIES)
    lines.extend([
        "",
        "## Source Artifact Digests",
        "",
        "All source files are identified by logical filenames; local absolute paths and timestamps are deliberately omitted.",
        "",
        "| Source | SHA-256 |",
        "|---|---|",
    ])
    lines.extend(f"| `{name}` | `{digest}` |" for name, digest in sorted(comparison["input_artifact_sha256"].items()))
    lines.extend(["", "These results describe the preserved experiment; no adapter was retrained or selected using these evaluation scores.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    groups, input_hashes = load_and_validate(args.evaluation_root)
    flags = {group: protocol_flags(result) for group, result in groups.items()}
    pairwise = {}
    for baseline, candidate in (("A", "B"), ("A", "C"), ("B", "C")):
        pairwise[f"{candidate}-minus-{baseline}"] = {
            protocol: paired_result(flags[baseline][protocol], flags[candidate][protocol])
            for protocol in flags[baseline]
        }
    manifest = groups["A"]["manifest"]
    gsm_ids = manifest["gsm_ids"]
    comparison = {
        "schema_version": 1,
        "status": "completed",
        "scope": {
            "static_probe_samples": 30,
            "historical_subset_samples": 28,
            "gsm8k_samples": len(gsm_ids),
            "gsm8k_ids": gsm_ids,
            "gsm8k_scope": "full 1319 frozen requests" if len(gsm_ids) == 1319 and set(gsm_ids) == set(range(1319)) else "gate or partial subset; not full",
        },
        "bootstrap": {"method": "paired item percentile", "seed": 42, "rounds": 5000, "confidence_level": 0.95},
        "checks": {
            "completed_summaries_and_artifact_hashes_valid": True,
            "sample_indices_and_prompt_digests_match": True,
            "generation_frozen_hashes_and_environment_match": True,
            "adapter_hashes_distinct": True,
        },
        "subject_adapter_sha256": {group: result["manifest"]["adapter_sha256"] for group, result in groups.items()},
        "shared_protocol_identity": {key: manifest[key] for key in SHARED_IDENTITY_KEYS},
        "group_metrics": {
            group: {
                protocol: {"samples": len(values), "pass_at_1": round(sum(values.values()) / len(values), 8), "bootstrap_ci_95": percentile_interval([values[index] for index in sorted(values)])}
                for protocol, values in protocols.items()
            }
            for group, protocols in flags.items()
        },
        "pairwise": pairwise,
        "input_artifact_sha256": dict(sorted(input_hashes.items())),
        "claim_boundaries": list(CLAIM_BOUNDARIES),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_root / "comparison.json"
    report_path = args.output_root / "L4_REPORT.md"
    comparison_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    report_path.write_text(make_report(comparison), encoding="utf-8", newline="\n")
    print(json.dumps({"status": "completed", "comparison_sha256": sha256(comparison_path), "report_sha256": sha256(report_path), "gsm8k_samples": len(gsm_ids)}, sort_keys=True))


if __name__ == "__main__":
    main()
