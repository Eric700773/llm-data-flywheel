# Legacy Stage 2 Engine Benchmark (Superseded as L1 Evidence)

> Blueprint correction: this flat-text experiment is retained only as an L0
> engine throughput/determinism benchmark. It is not the post-training L1
> governance pipeline. The blueprint-aligned SFT/DPO/RLVR implementation and
> evidence are documented in `docs/experiments/stage2_tri_state/`.

## Scope

Stage 2 stays inside the text-only WSL environment created in Stage 1. It adds:

- a deterministic 30,000-record controlled corpus;
- 500 external benchmark questions;
- basic normalization and noise filtering;
- exact MD5 and MinHash-LSH deduplication;
- word n-gram benchmark decontamination;
- fused versus unfused throughput and process-tree RSS measurements.

No semantic embedding or LLM review is implemented here. The 500 hard semantic
rewrites intentionally remain as the controlled input for Stage 3.

## Corpus composition

| Category | Records | Intended outcome |
|---|---:|---|
| Clean unique | 25,000 | Keep |
| Exact duplicate | 1,000 | Exact dedup removes |
| Near duplicate | 1,000 | MinHash removes |
| Format-variant duplicate | 500 | Normalize, then exact dedup removes |
| Short noise | 500 | Length filter removes |
| Repetition noise | 500 | Repetition filter removes |
| Exact benchmark leak | 500 | n-gram filter removes |
| Lexical benchmark rewrite | 500 | n-gram filter removes |
| Semantic benchmark rewrite | 500 | Keep for Stage 3 review |

Expected final output: 25,500 records.

## Fusion boundary

The fused mode directly instantiates upstream `FusedSequentialBatchOp` with the
five batch-local Level 1 mapper/filter operators. With `datasets==5.2.0`, a
batched map supplies `LazyBatch`, while the upstream fused executor validates
for a literal `dict`. The whitelist runner performs one shallow `dict(batch)`
conversion at the stage boundary and then directly invokes the upstream
`FusedSequentialBatchOp.process_batched()` implementation. No fused execution
logic is copied or reimplemented.

Exact deduplication, MinHash clustering, and benchmark decontamination remain
separate dataset-level stages. This is the largest semantics-preserving fusion
boundary supported by the upstream class.

Both modes run the same operator parameters and write canonical JSONL. The
benchmark rejects the comparison unless every measured output SHA-256 is
identical.

## MinHash dependencies

The upstream operator implements SHA-1 MinHash directly and does not require
`datasketch`. SciPy is used only when bands and rows are selected automatically.
The recipe fixes `num_bands: 8` and `num_rows_per_band: 8`, so Stage 2 adds no
package beyond the Stage 1 lock. `requirements-stage2.lock` records the actual
environment; `datasketch` and `scipy` must remain absent.

## Reproduce

Run from the repository root in WSL:

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_stage2_corpus.py
python custom_pipeline/scripts/benchmark_stage2.py --repeats 3
python custom_pipeline/scripts/verify_stage2.py
```

The benchmark performs one warmup for each mode, followed by three measured
runs per mode in alternating order. Evidence is written under
`custom_pipeline/evidence/stage2/`.
