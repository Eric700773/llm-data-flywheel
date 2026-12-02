# Blueprint Correction Audit

The mandatory reference is `PROJECT2_DATA_JUICER_GOVERNANCE_BLUEPRINT_ZH.md`
at the workspace root.

## Stage 1 / L0

Stage 1 remains valid: upstream v1.6.3 is locked, LICENSE is unchanged, NOTICE
records provenance, the WSL ext4 virtual environment is isolated, and the
text-only whitelist runner avoids Ray/Torch. Repository-level L0 fusion evidence
comes from the retained legacy engine benchmark, not from the 100-row smoke
recipe itself.

## Original Stage 2 finding

The original flat-text experiment was not valid L1 evidence because it lacked
SFT/DPO/RLVR schemas, PII governance, field-aware Prompt deduplication, and the
three blueprint-required validators. Its throughput evidence is retained but
its L1 claim is superseded.

## Corrected Stage 2

The corrected pipeline implements all required L1 capabilities under
`custom_pipeline/ops/tri_state_filters.py`, uses upstream PII/MD5/MinHash, and
produces separate training outputs and audit sidecars. Two independent runs
passed 23 programmatic checks. See `docs/experiments/stage2_tri_state/`.

## Next stage started and completed locally

The Prompt-Only L2 stage implements upstream word 8-gram screening, a 2% library
alert, pinned fastembed/ONNX Top-K retrieval, deterministic local review, an
optional cached DeepSeek interface, 100 hard negatives, two-run SHA-256 checks,
and 20 boundary samples. The DeepSeek backend was not called because no API use
was authorized; local reproducible evidence is primary. See
`docs/experiments/stage3_l2/`.

All reported quality rates are synthetic-fixture measurements and must not be
presented as public-dataset or production estimates.
