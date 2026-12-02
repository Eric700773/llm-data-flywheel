# Stage 2 Audit Report

## Locked scope

- Upstream: Data-Juicer `v1.6.3`, commit
  `b5fb99b8b4b7cc34a49e79e7f7cf0f48ddb7d26c`
- Runtime: WSL2, Python 3.12.13, single main process
- Corpus: 30,000 deterministic synthetic text records
- Benchmark reference: 500 deterministic synthetic questions
- No Ray, Spark, Torch, Transformers, SciPy, datasketch, OpenCV, or AV

## Quality funnel

| Checkpoint | Records | Removed at step |
|---|---:|---:|
| Input | 30,000 | - |
| Basic cleaning and filtering | 29,000 | 1,000 |
| Exact deduplication | 27,500 | 1,500 |
| MinHash deduplication | 26,500 | 1,000 |
| Word 5-gram decontamination | 25,500 | 1,000 |

The final 25,500 records contain 25,000 clean unique samples and 500 hard
semantic rewrites. Exact benchmark leaks and lexical rewrites were removed at
500/500 each. The semantic rewrites are intentionally retained for Stage 3;
Stage 2 does not claim semantic contamination detection.

## Fusion experiment

One warmup per mode was followed by three measured runs per mode. Measured
order alternated to reduce order bias:

`unfused, fused, fused, unfused, unfused, fused`

| Metric (median) | Unfused | Fused | Change |
|---|---:|---:|---:|
| Level 1 time | 6.256 s | 4.190 s | 1.493x faster |
| Level 1 throughput | 4,795.659 rec/s | 7,160.721 rec/s | +49.3% |
| End-to-end time | 78.615 s | 61.906 s | 1.270x faster |
| End-to-end throughput | 381.605 rec/s | 484.604 rec/s | +27.0% |
| Peak RSS | 665.379 MB | 679.754 MB | +14.375 MB |
| Peak RSS delta | 486.375 MB | 500.742 MB | +14.367 MB |

All six measured runs produced 25,500 records with the identical SHA-256:

`f8ed9aa47e9411ae23fdcf3316007838fd411c2599d2eba68de133190ea88a03`

## Fusion implementation boundary

The fused mode directly uses upstream `FusedSequentialBatchOp` for the five
batch-local Level 1 operators. `datasets==5.2.0` supplies `LazyBatch`, while the
upstream fused executor accepts a literal `dict`; the whitelist runner applies
`dict(batch)` at that boundary and then calls upstream
`FusedSequentialBatchOp.process_batched()`.

Exact deduplication, MinHash clustering, and n-gram decontamination are not
batch-local and remain separate. No custom fusion algorithm was implemented.

## MinHash decision

The selected upstream MinHash configuration uses 64 permutations with 8 bands
and 8 rows per band. Near-duplicate injections differ by one trailing token;
all 1,000 were removed and no clean or contamination-category sample was
removed at this stage. Explicit band parameters avoid the optional SciPy
parameter search. Upstream implements the hashing directly, so datasketch is
not required.

## Reproduce

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_stage2_corpus.py
python custom_pipeline/scripts/benchmark_stage2.py --repeats 3
python custom_pipeline/scripts/verify_stage2.py
```

Expected verifier result: `"status": "passed"` with all eleven checks true.
