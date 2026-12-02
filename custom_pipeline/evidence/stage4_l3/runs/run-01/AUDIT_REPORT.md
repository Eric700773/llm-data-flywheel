# L3 Intrinsic Audit Report

## Scope

- Input: blueprint-corrected Stage 2 SFT output
- Proxy: quantized GPT-2 ONNX, no Torch
- IFD rule: reject `IFD >= 1.0`
- Repr rule: descending IFD score, maximum cosine similarity <= 0.99
- Core-set budget: 2,000

## Funnel

| Checkpoint | Records | Retention |
|---|---:|---:|
| Input | 8,000 | 100.00% |
| IFD < 1.0 | 4,295 | 53.69% |
| DEITA Repr core | 1,776 | 22.20% |

IFD >= 1.0 removed 3,705 records. IFD median was
0.987956; the valid pool was sorted from higher IFD
(more difficult while still instruction-helped) to lower IFD before diversity
filtering.

## Spectral Diversity

| Metric | Before | Selected core | Ratio |
|---|---:|---:|---:|
| Vendi Score | 1.315996 | 1.343363 | 1.0208 |
| Partition entropy | 3.196625 | 3.172892 | 0.9926 |
| Normalized partition entropy | 0.922351 | 0.915503 | 0.9926 |
| Effective partitions | 24.449877 | 23.876428 | 0.9765 |

## Interpretation Boundary

This input is a deterministic synthetic SFT fixture with a strongly repeated
prompt/response template. The run validates the IFD, greedy representation
filter, spectral audit, and reproducibility mechanics. It does not establish
that the selected core is superior on real instruction data or downstream
model quality; that claim requires the later L4 controlled ablation.

## Determinism

The verifier compares two independent runs of `selected.jsonl`, `scores.jsonl`,
`audit.json`, and this report by SHA-256. Runtime/cache counters are stored in a
separate non-audit metrics file.
