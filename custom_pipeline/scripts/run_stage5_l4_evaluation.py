#!/usr/bin/env python3
"""Resume local adapter evaluation without treating exposed probes as clean tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_CLEAN_INDICES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def request(worker_url, path, payload=None, timeout=900):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(worker_url.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def bootstrap_ci(flags, rounds=5000):
    if not flags:
        return None
    rng = random.Random(42)
    values = sorted(sum(flags[rng.randrange(len(flags))] for _ in flags) / len(flags) for _ in range(rounds))
    return [round(values[int(0.025 * rounds)], 6), round(values[int(0.975 * rounds)], 6)]


def verify_gsm8k(prediction, target):
    strict = re.findall(r"#### (\-?[0-9\.\,]+)", prediction)
    reference = re.findall(r"#### (\-?[0-9\.\,]+)", target)
    if not reference:
        raise ValueError("GSM8K reference has no strict numeric target")
    expected = reference[0].replace(",", "").rstrip(".")
    strict_value = strict[0].replace(",", "").rstrip(".") if strict else None
    flexible = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", prediction)
    flexible_value = (flexible[-1][0] or flexible[-1][1]).replace(",", "").replace("$", "").rstrip(".") if flexible else None
    return {"strict": strict_value == expected, "flexible": flexible_value == expected, "strict_value": strict_value, "flexible_value": flexible_value, "target_value": expected}


def frozen_gsm_rows(path, limit):
    unique = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = int(row["doc_id"])
            if sample_id in unique:
                if unique[sample_id]["arguments"] != row["arguments"] or unique[sample_id]["target"] != row["target"]:
                    raise ValueError(f"Conflicting frozen GSM8K entries for {sample_id}")
                continue
            unique[sample_id] = row
    rows = [unique[index] for index in sorted(unique)]
    if limit:
        rows = rows[:limit]
    if len(rows) != (limit or 1319):
        raise ValueError("Frozen GSM8K sample count does not match requested scope")
    return rows


def load_checkpoint(path, run_hash):
    if not path.exists():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if len({row["sample_index"] for row in records}) != len(records):
        raise ValueError(f"Duplicate sample IDs in {path.name}")
    for row in records:
        if row.get("run_hash") != run_hash or row.get("prediction_sha256") != hashlib.sha256(row["prediction"].encode()).hexdigest():
            raise ValueError(f"Checkpoint identity or content mismatch in {path.name}")
    return records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["A", "B", "C"], required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--benchmark-path", type=Path, required=True)
    parser.add_argument("--gsm-samples-path", type=Path, required=True)
    parser.add_argument("--project1-backend", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.home() / ".cache" / "data-juicer-l4" / "evaluation")
    parser.add_argument("--worker-url", default="http://127.0.0.1:8011")
    parser.add_argument("--gsm-limit", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gsm_limit < 0:
        raise ValueError("gsm-limit must be nonnegative; 0 means full 1319")
    sys.path.insert(0, str(args.project1_backend))
    from app.services.calibrated_judge_service import verify_single_rollout
    from app.services.perturbation_service import generate_dynamic_variant

    benchmark = json.loads(args.benchmark_path.read_text(encoding="utf-8"))
    gsm_rows = frozen_gsm_rows(args.gsm_samples_path, args.gsm_limit)
    health = request(args.worker_url, "/health", timeout=120)
    if not health.get("available"):
        raise RuntimeError("Worker CUDA is unavailable")
    identity = {
        "schema_version": 2,
        "group": args.group,
        "adapter_sha256": sha256(args.adapter_path / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256(args.adapter_path / "adapter_config.json"),
        "static_sha256": sha256(args.benchmark_path),
        "gsm_sample_log_sha256": sha256(args.gsm_samples_path),
        "judge_sha256": sha256(args.project1_backend / "app" / "services" / "calibrated_judge_service.py"),
        "perturbation_sha256": sha256(args.project1_backend / "app" / "services" / "perturbation_service.py"),
        "gsm_ids": [int(row["doc_id"]) for row in gsm_rows],
        "generation": {"max_tokens": 512, "temperature": 0.0, "seed": 42, "enable_thinking": False, "load_in_4bit": True},
        "environment": {key: health.get(key) for key in ("torch", "torch_cuda", "transformers", "peft", "bitsandbytes", "gpu")},
        "claim_boundary": "Static probes were exposed to A; historical Clean labels are not clean for this comparison. Dynamic prompts are entity/distractor variants, not independent unseen tasks. GSM8K is frozen request replay, not a new native lm-eval run.",
    }
    run_hash = canonical_hash(identity)
    output_dir = args.output_root / f"group_{args.group}"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Existing run manifest differs; use a new output root")
    else:
        write_json(manifest_path, identity)

    paths = {name: output_dir / f"{name}_items.json" for name in ("static", "dynamic", "gsm8k_gate")}
    results = {name: load_checkpoint(path, run_hash) for name, path in paths.items()}
    request(args.worker_url, "/release", {}, timeout=120)
    for index, row in enumerate(benchmark):
        prompt = str(row["instruction"])
        expected = str(row["output"])
        verifier = str(row.get("verifier_type") or "exact_match")
        if verifier not in {"math_numeric", "json_format", "code_sandbox", "exact_match"}:
            raise ValueError("Only deterministic project-one verifiers are allowed")
        unit_test = row.get("unit_test") or row.get("test") or row.get("unit_test_code")
        for mode, actual_prompt in (("static", prompt), ("dynamic", generate_dynamic_variant(prompt, expected, seed=42 + index)["perturbed_prompt"])):
            if any(item["sample_index"] == index for item in results[mode]):
                continue
            payload = {"model": "local-qwen3.5-2b", **identity["generation"], "messages": [{"role": "user", "content": actual_prompt}], "adapter_path": str(args.adapter_path), "evidence_request_id": f"l4-{run_hash[:12]}-{mode}-{index:03d}"}
            response = request(args.worker_url, "/v1/chat/completions", payload)
            prediction = response["choices"][0]["message"]["content"]
            check = verify_single_rollout(prompt=actual_prompt, prediction=prediction, expected_answer=expected, verifier_type=verifier, unit_test_code=unit_test)
            results[mode].append({
                "run_hash": run_hash, "sample_index": index, "category": row.get("category", "general"),
                "historical_clean_subset": index in LEGACY_CLEAN_INDICES,
                "exposed_to_A": True, "independent_unseen": False,
                "prompt_sha256": hashlib.sha256(actual_prompt.encode()).hexdigest(),
                "prediction": prediction, "prediction_sha256": hashlib.sha256(prediction.encode()).hexdigest(),
                "passed": bool(check["passed"]), "score": float(check.get("score", 0.0)), "reason": check.get("reason"),
                "finish_reason": response["choices"][0].get("finish_reason"), "usage": response.get("usage"),
            })
            write_json(paths[mode], results[mode])
            print(json.dumps({"group": args.group, "mode": mode, "completed": len(results[mode]), "passed": bool(check["passed"])}), flush=True)

    for row in gsm_rows:
        index = int(row["doc_id"])
        if any(item["sample_index"] == index for item in results["gsm8k_gate"]):
            continue
        messages = json.loads(row["arguments"]["gen_args_0"]["arg_0"][0])
        payload = {"model": "local-qwen3.5-2b", **identity["generation"], "messages": messages, "stop": ["Question:", "</s>", "<|im_end|>"], "adapter_path": str(args.adapter_path), "evidence_request_id": f"l4-{run_hash[:12]}-gsm8k-{index:04d}"}
        response = request(args.worker_url, "/v1/chat/completions", payload)
        prediction = response["choices"][0]["message"]["content"]
        check = verify_gsm8k(prediction, row["target"])
        results["gsm8k_gate"].append({"run_hash": run_hash, "sample_index": index, "request_messages_sha256": canonical_hash(messages), "prediction": prediction, "prediction_sha256": hashlib.sha256(prediction.encode()).hexdigest(), **check, "finish_reason": response["choices"][0].get("finish_reason"), "usage": response.get("usage")})
        write_json(paths["gsm8k_gate"], results["gsm8k_gate"])
        print(json.dumps({"group": args.group, "mode": "gsm8k", "completed": len(results["gsm8k_gate"]), "strict": check["strict"]}), flush=True)

    def summarize(items, legacy_only=False):
        subset = [item for item in items if not legacy_only or item.get("historical_clean_subset")]
        flags = [int(item["passed"]) for item in subset]
        return {"samples": len(flags), "pass_at_1": sum(flags) / len(flags) if flags else None, "ci_95": bootstrap_ci(flags), "not_clean_for_A": True}

    gsm_items = results["gsm8k_gate"]
    summary = {
        "status": "completed", "group": args.group, "run_hash": run_hash,
        "protocols": {
            "exposed_static_probe_30": summarize(results["static"]),
            "historical_clean_static_28_exposed_to_A": summarize(results["static"], True),
            "entity_distractor_variant_30": summarize(results["dynamic"]),
            "historical_subset_dynamic_28_exposed_to_A": summarize(results["dynamic"], True),
            "gsm8k_frozen_replay": {"samples": len(gsm_items), "strict_pass_at_1": sum(item["strict"] for item in gsm_items) / len(gsm_items), "flexible_pass_at_1": sum(item["flexible"] for item in gsm_items) / len(gsm_items), "strict_ci_95": bootstrap_ci([int(item["strict"]) for item in gsm_items]), "scope": "full 1319" if len(gsm_items) == 1319 else "gate subset only"},
        },
        "artifact_sha256": {name: sha256(path) for name, path in paths.items()},
        "claim_boundary": identity["claim_boundary"],
    }
    write_json(output_dir / "summary.json", summary)
    request(args.worker_url, "/release", {}, timeout=120)
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
