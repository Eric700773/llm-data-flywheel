# Stage 2 Correction: Tri-State Post-Training Governance

## Why correction was required

The original Stage 2 flattened every record into `text` and combined basic
filtering, deduplication, and whole-record 5-gram contamination filtering. The
project blueprint requires L1 to govern SFT, DPO, and RLVR schemas separately,
use Prompt-only deduplication, call upstream PII redaction, and keep L2
contamination logic in the following stage.

The old experiment remains available only as an L0 performance benchmark.

## Corrected implementation

- `custom_pipeline/ops/tri_state_filters.py`
  - `sft_schema_ast_filter`: role alternation, nonempty replies, Python AST.
  - `dpo_pair_hygiene_filter`: unequal pair, symmetric length ratio <= 1.5,
    score margin >= 0.2.
  - `rlvr_verifiability_filter`: extractable math truth, syntactically valid
    code tests/solution, optional pass-rate band 0.1-0.9.
- Upstream `pii_redaction_mapper` runs before validation.
- Upstream exact MD5 and MinHash operate only on a temporary Prompt projection.
- Audit labels live only in `custom_pipeline/data/stage2_tri_state/truth.jsonl`.
  Training outputs contain no sample ID, source object, or audit labels.

## Evidence

Each state contains 10,000 records:

| State | Input | Schema-valid | Exact Prompt dedup | MinHash Prompt dedup |
|---|---:|---:|---:|---:|
| SFT | 10,000 | 8,800 | 8,400 | 8,000 |
| DPO | 10,000 | 8,800 | 8,400 | 8,000 |
| RLVR | 10,000 | 8,800 | 8,400 | 8,000 |

For every state and both independent runs:

- TP=1,200, FP=0, TN=8,800, FN=0;
- invalid recall=1.0;
- valid precision=1.0;
- hard-negative FPR=0;
- 200 synthetic email occurrences were redacted and zero raw occurrences
  remained;
- prediction manifests and final output SHA-256 values matched across runs.

Final quality checks:

- SFT Python AST valid rate: 100%;
- DPO maximum symmetric length ratio: 1.0734;
- DPO minimum score margin: 0.6;
- all RLVR pass rates remain inside [0.1, 0.9].

These are deterministic synthetic-fixture results, not estimates of real-world
dataset error rates.

## Reproduce

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_stage2_tri_state.py
python custom_pipeline/scripts/run_stage2_tri_state.py --run-label run-01
python custom_pipeline/scripts/run_stage2_tri_state.py --run-label run-02
python custom_pipeline/scripts/verify_stage2_tri_state.py
```

Machine-readable result:
`custom_pipeline/evidence/stage2_tri_state/verification.json`.
