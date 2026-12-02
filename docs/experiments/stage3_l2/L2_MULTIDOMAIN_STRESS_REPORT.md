# L2 Multidomain Diversity Stress Test

## Constraint

This test reuses the existing Prompt-Only 8-gram, pinned fastembed CPU
retrieval, and unchanged local deterministic reviewer. No threshold or rule was
modified for these fixtures. No external dataset was downloaded and the
DeepSeek reviewer was not called.

The 90 blind records come from 30 separately authored literal groups:

- 10 multi-step applied-math scenarios;
- 10 Python code-generation contracts;
- 10 number-free general-knowledge or reasoning questions.

Each group contains the benchmark original, one semantic rewrite that should be
intercepted, and one same-topic hard negative that should be released. Labels
are stored in a separate truth sidecar.

## Final-cascade results

| Domain | Precision | Recall | Hard-negative FPR | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Applied math | 0.9333 | 0.7000 | 0.1000 | 14 | 1 | 9 | 6 |
| Python code | 0.6500 | 0.6500 | 0.7000 | 13 | 7 | 3 | 7 |
| General text | 0.6111 | 0.5500 | 0.7000 | 11 | 7 | 3 | 9 |
| Overall | 0.7170 | 0.6333 | 0.5000 | 38 | 15 | 15 | 22 |

All 30 exact originals were intercepted. Semantic rewrites were intercepted at:

- math: 4/10;
- code: 3/10;
- general text: 1/10;
- overall: 8/30.

Hard-negative false positives were:

- math: 1/10;
- code: 7/10;
- general text: 7/10;
- overall: 15/30.

## Surface 8-gram baseline

The Prompt-Only 8-gram stage alone achieved overall precision 0.8333, recall
0.5000, and hard-negative FPR 0.2000. It caught exact originals but missed all
30 semantic rewrites. Its 40% library hit rate triggered the configured 2%
alert.

## What remained relatively robust

The local reviewer was most reliable on applied-math items whose equivalent
formulations preserved numeric and operation signatures. It caught four of ten
deep rewrites and rejected nine of ten hard negatives. Exact benchmark copies
were consistently caught in every domain.

## Failure modes

1. **Applied math signature brittleness.** Six of ten rewrites were missed when
   paraphrasing changed the lexical operation signature even though quantities
   and task intent were preserved. One reverse-direction discount question was
   falsely treated as equivalent.
2. **Code contract blindness.** Seven hard negatives were falsely intercepted.
   The current rules do not reliably distinguish contiguous from noncontiguous,
   BFS from DFS, first from last occurrence, inclusive from half-open ranges,
   or clockwise from counterclockwise when the surrounding topic is nearly
   identical. Seven semantic code rewrites were also missed.
3. **Number-free semantic weakness.** Only one of ten general-text rewrites was
   caught, while seven of ten same-topic different questions were falsely
   intercepted. The number/operation signatures that helped arithmetic are
   mostly empty here, leaving cosine and token overlap unable to determine task
   equivalence.

## Decision

The controlled single-template result from the original L2 test does not
generalize to this hand-authored multidomain set. The current local reviewer is
not sufficient as the final semantic equivalence gate for code and number-free
text, and it remains incomplete for diverse applied math.

**Recommendation: proceed to Scheme 2 before claiming cross-domain rewrite
coverage.** Scheme 2 should use a separately frozen real-question blind set and
the already integrated cached DeepSeek reviewer, while retaining the local
pipeline as the deterministic baseline. API review should target only retrieved
candidates, keep truth labels inaccessible to inference, and report per-domain
Precision/Recall/hard-negative FPR independently.

## Evidence and reproduction

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_l2_multidomain_stress.py
python custom_pipeline/scripts/run_stage3_l2.py \
  --dataset-key stage3_l2_multidomain \
  --evidence-key stage3_l2_multidomain \
  --run-label stress-01
python custom_pipeline/scripts/verify_l2_multidomain_stress.py
```

Machine-readable metrics:
`custom_pipeline/evidence/stage3_l2_multidomain/verification.json`.

Boundary evidence contains two intercepted positives and two released hard
negatives from each domain:
`custom_pipeline/evidence/stage3_l2_multidomain/boundary_samples.jsonl`.
