# Stage 3 / L2 Prompt-Only Decontamination

## Pipeline

1. Project records are projected to Prompt only. Responses, chosen/rejected
   answers, ground truth, tests, and rewards are excluded.
2. `prompt_only_8gram_contamination_filter` subclasses the upstream
   `benchmark_contamination_filter`, fixes word 8-grams, and applies the same
   versioned normalizer to reference and candidate prompts.
3. A pinned fastembed CPU ONNX model performs exact Top-5 cosine retrieval.
4. All 8-gram hits or vector candidates enter the deterministic local reviewer.
   It requires calibrated cosine/token thresholds plus matching number and
   operation signatures. The reviewer may overturn 8-gram template false
   positives.
5. A DeepSeek OpenAI-compatible reviewer with SQLite caching is implemented as
   an optional backend. It was disabled and not called in the reproducible run;
   no API key or external prompt transfer occurred.

## Blind set

Labels are stored in a separate sidecar and are not visible to the runner:

| Category | Count | Positive |
|---|---:|---:|
| Exact benchmark item | 100 | yes |
| Lexical rewrite | 100 | yes |
| Semantic rewrite | 100 | yes |
| Same-domain hard negative | 100 | no |
| Clean negative | 100 | no |

## Results

| Layer | Precision | Recall | FPR | Hard-negative FPR |
|---|---:|---:|---:|---:|
| Upstream Prompt-only 8-gram | 0.8125 | 0.4333 | 0.1500 | 0.3000 |
| Local semantic reviewer | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| Final reviewed cascade | 1.0000 | 1.0000 | 0.0000 | 0.0000 |

Retrieval Recall@1/3/5 was 1.0. The per-library 8-gram rate was 32%, so the 2%
alert fired. Two cached runs produced identical prediction SHA-256 values.

The large improvement is on a deliberately controlled synthetic blind set. It
demonstrates the pipeline mechanics and the hard-negative failure mode of
surface matching; it does not establish real benchmark performance.

## Pinned model

- Logical model: `BAAI/bge-small-en-v1.5`
- ONNX repository revision:
  `aa8f8b060edb00e03bfdd08813a2949946c8ba55`
- `model_optimized.onnx` SHA-256:
  `51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431`

The model is stored in the WSL user cache, not in the repository.

## Reproduce

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_stage3_l2_blind_set.py
python custom_pipeline/scripts/run_stage3_l2.py --run-label run-01
python custom_pipeline/scripts/run_stage3_l2.py --run-label run-02
python custom_pipeline/scripts/verify_stage3_l2.py
```

Machine-readable result: `custom_pipeline/evidence/stage3_l2/verification.json`.
The 20-item boundary review is in
`custom_pipeline/evidence/stage3_l2/boundary_samples.jsonl`.
