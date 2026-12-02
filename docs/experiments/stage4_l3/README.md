# Blueprint L3: Superfiltering IFD, DEITA Repr Filter, and Intrinsic Audit

## Scope

This stage uses the corrected Stage 2 SFT output and implements only blueprint
L3. It does not train a model or enter L4.

- Input: 8,000 deterministic SFT records
- Proxy LM: pinned quantized GPT-2 ONNX, CPU only
- IFD: `exp(NLL(response | prompt) - NLL(response))`
- Rejection rule: `IFD >= 1.0`
- Value ordering: descending IFD among valid records
- Repr Filter: greedy keep when max cosine to the previously selected core is
  at most `0.99`
- Target budget: at most 2,000; no random fill when the distance constraint
  exhausts eligible candidates
- Intrinsic audit: fastembed kernel Vendi Score and deterministic spherical
  partition entropy with 32 partitions

## Funnel

| Checkpoint | Records | Removed | Retention from input |
|---|---:|---:|---:|
| Stage 2 SFT input | 8,000 | - | 100.00% |
| IFD < 1.0 | 4,295 | 3,705 | 53.69% |
| DEITA-style core | 1,776 | 2,519 from valid pool | 22.20% |

IFD distribution:

| Min | P25 | Median | Mean | P75 | Max |
|---:|---:|---:|---:|---:|---:|
| 0.6349 | 0.9058 | 0.9880 | 0.9947 | 1.0754 | 1.6516 |

## Diversity audit

| Metric | Before | Selected core | Change |
|---|---:|---:|---:|
| Vendi Score | 1.315996 | 1.343363 | +2.08% |
| Spectral entropy | 0.274594 | 0.295176 | +7.50% |
| Partition entropy | 3.196625 | 3.172892 | -0.74% |
| Normalized partition entropy | 0.922351 | 0.915503 | -0.74% |
| Effective partitions | 24.449877 | 23.876428 | -2.35% |

The selected set did not collapse in spectral effective rank, but partition
balance decreased slightly. The result does not support a claim that every
notion of diversity improved.

## Determinism

Two independent cached executions produced identical SHA-256 for all four
artifacts:

| Artifact | SHA-256 |
|---|---|
| `selected.jsonl` | `dc2097864a37afda0e9532ff04775a8ea395aa0371d78daedbd673225a2d965c` |
| `scores.jsonl` | `2150a82139df1ef3aefa542551fdc4e6a50199b86494c0f1bc770a0402b6e58d` |
| `audit.json` | `e0cf55bd8c0e60f8aa8eb78837c9d50c445d24b968d9ec60ac314995f733c08f` |
| `AUDIT_REPORT.md` | `7586b31376a34b252582e8f1c99d2ce4b68fc5a83ff8450a5eb2eea8e9ce9459` |

Machine verification passed all 12 checks in
`custom_pipeline/evidence/stage4_l3/verification.json`.

## Models and environment

Proxy model:

- Repository: `Xenova/gpt2`
- Revision: `bf2c7f02e0b826c60d03af341171bde20893da66`
- Quantized ONNX SHA-256:
  `419f6a0fe721ce9f41f35512347c58132b2e178310454231ca6ec04ff5029445`
- Tokenizer SHA-256:
  `bf29bb3c27ce3d0ad5bcf3de258bd0e2a607c6f3154b0a0c7f1ffdee94a53ed9`

Representation model remains the pinned local BGE-small ONNX model from L2.
Both models live in the WSL user cache, not in the repository. The Python
environment is frozen in `custom_pipeline/requirements-stage4.lock`; Torch,
Transformers, Ray, and Spark remain absent.

## Reproduce

After placing the pinned models in the WSL native user cache:

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
uv pip install --requirement custom_pipeline/requirements-stage4.lock

python custom_pipeline/scripts/run_stage4_l3.py --run-label run-01
python custom_pipeline/scripts/run_stage4_l3.py --run-label run-02
python custom_pipeline/scripts/verify_stage4_l3.py
```

Expected final verifier status: `passed` and all twelve checks `true`.

Canonical audit artifacts:

- `custom_pipeline/evidence/stage4_l3/audit.json`
- `custom_pipeline/evidence/stage4_l3/AUDIT_REPORT.md`

## Claim boundary

The source is a deterministic synthetic SFT fixture with highly repeated
structure. These results validate the algorithms, filtering behavior,
intrinsic metrics, caching, and reproducibility. They do not prove downstream
training gains or real-dataset quality; that requires the later L4 controlled
ablation, which was not executed here.
