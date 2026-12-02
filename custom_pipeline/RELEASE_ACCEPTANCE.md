# Engineering release acceptance

## Verified

The CPU regression suite passed 9 tests using the independent WSL Python
3.12 environment. Coverage includes SFT/DPO/RLVR decisions, PII redaction,
conservative code/verifier redaction quarantine, exact and actual MinHash
near-duplicate removal, short English/Chinese prompt protection, stale stats
rejection, fenced Python syntax checks, ambiguous math truth, assertion-free
tests, non-finite preference scores, invalid JSON, nonempty output refusal,
and byte-identical repeated outputs.

Command:

```bash
python -m unittest discover -s custom_pipeline/tests -v
```

## Scope

The supported user-facing command is `python -m custom_pipeline govern`.
It is basic rule-based governance, not a proof of semantic equivalence or code
correctness. Runtime dependency installation is disabled in that entry point.
Schema safety was hardened after the historical stage experiments; their old
JSON evidence was not regenerated or overwritten and does not attest to the
new edge cases.

## Frozen experiments

L4 training and gate inference finished before the engineering freeze.
`custom_pipeline/evidence/stage5_l4/archived_engineering_v1/` records the
paired result archive and `experiment_validity.json` records the limitations.
No additional GPU job, training run, full GSM8K pass or DeepSeek call is part
of this release. L4 strict scientific acceptance is explicitly false.

## Release data policy

Publish code, recipes, dependency locks, small unit fixtures and sanitized
summary evidence only. Exclude input corpora, training exports, quarantine
records, models, adapters, databases, cache, partial exports and credentials.
Large inputs can be regenerated using the preserved fixture scripts; they are
not published as real-world training corpora.
