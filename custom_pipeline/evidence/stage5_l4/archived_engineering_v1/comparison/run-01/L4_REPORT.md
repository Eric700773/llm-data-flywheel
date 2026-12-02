# L4 Paired Evaluation Report

## Scope And Integrity

A/B/C input result artifacts, per-item prediction hashes, shared frozen request digests, generation settings, and runtime identity were validated before comparison. Adapter weight hashes are distinct.

GSM8K scope: 10 unique frozen request-replay items (gate or partial subset; not full).

Intervals use paired item resampling with seed 42 and 5,000 rounds. Every reported delta is candidate minus baseline; paired delta intervals are not inferred from separate score intervals.

## Pairwise Results

| Contrast | Protocol | N | Baseline | Candidate | Delta | Paired 95% CI | Improved / Regressed / Both Pass / Both Fail |
|---|---|---:|---:|---:|---:|---|---|
| B-minus-A | static_all30 | 30 | 0.3667 | 0.6667 | +0.3000 | [+0.0667, +0.5333] | 12 / 3 / 8 / 7 |
| B-minus-A | static_legacy28 | 28 | 0.3571 | 0.6786 | +0.3214 | [+0.0714, +0.5714] | 12 / 3 / 7 / 6 |
| B-minus-A | dynamic_all30 | 30 | 0.3667 | 0.4000 | +0.0333 | [-0.2000, +0.2667] | 7 / 6 / 5 / 12 |
| B-minus-A | dynamic_legacy28 | 28 | 0.3571 | 0.4286 | +0.0714 | [-0.1786, +0.3214] | 7 / 5 / 5 / 11 |
| B-minus-A | gsm_strict | 10 | 0.0000 | 0.0000 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 0 / 10 |
| B-minus-A | gsm_flexible | 10 | 0.1000 | 0.4000 | +0.3000 | [+0.1000, +0.6000] | 3 / 0 / 1 / 6 |
| C-minus-A | static_all30 | 30 | 0.3667 | 0.5000 | +0.1333 | [-0.1667, +0.4333] | 12 / 8 / 3 / 7 |
| C-minus-A | static_legacy28 | 28 | 0.3571 | 0.5357 | +0.1786 | [-0.1429, +0.4643] | 12 / 7 / 3 / 6 |
| C-minus-A | dynamic_all30 | 30 | 0.3667 | 0.3000 | -0.0667 | [-0.3333, +0.2000] | 8 / 10 / 1 / 11 |
| C-minus-A | dynamic_legacy28 | 28 | 0.3571 | 0.3214 | -0.0357 | [-0.3214, +0.2500] | 8 / 9 / 1 / 10 |
| C-minus-A | gsm_strict | 10 | 0.0000 | 0.5000 | +0.5000 | [+0.2000, +0.8000] | 5 / 0 / 0 / 5 |
| C-minus-A | gsm_flexible | 10 | 0.1000 | 0.5000 | +0.4000 | [+0.1000, +0.7000] | 4 / 0 / 1 / 5 |
| C-minus-B | static_all30 | 30 | 0.6667 | 0.5000 | -0.1667 | [-0.3333, +0.0000] | 1 / 6 / 14 / 9 |
| C-minus-B | static_legacy28 | 28 | 0.6786 | 0.5357 | -0.1429 | [-0.3214, +0.0000] | 1 / 5 / 14 / 8 |
| C-minus-B | dynamic_all30 | 30 | 0.4000 | 0.3000 | -0.1000 | [-0.3000, +0.1000] | 4 / 7 / 5 / 14 |
| C-minus-B | dynamic_legacy28 | 28 | 0.4286 | 0.3214 | -0.1071 | [-0.3214, +0.1071] | 4 / 7 / 5 / 12 |
| C-minus-B | gsm_strict | 10 | 0.0000 | 0.5000 | +0.5000 | [+0.2000, +0.8000] | 5 / 0 / 0 / 5 |
| C-minus-B | gsm_flexible | 10 | 0.4000 | 0.5000 | +0.1000 | [-0.2000, +0.4000] | 2 / 1 / 3 / 4 |

## Claim Boundaries

- All 30 static prompts were deliberately exposed to group A. The historical 28-item subset is not a clean holdout for this comparison.
- Ten code prompts injected into A had empty training answers; they establish prompt exposure, not complete solution leakage.
- Dynamic items are deterministic entity/distractor variants of exposed probes, not independent unseen tasks.
- Group C has not actually passed DeepSeek review; it is the offline L1 plus L3 selection artifact, not a fully validated L2 semantic-decontamination treatment.
- Training uses poor-quality, strongly repeated synthetic fixtures. This experiment cannot establish a causal or general downstream benefit from data governance.
- Matching full chat-template token counts does not establish equal assistant-supervised token budgets.
- Frozen GSM8K request replay is not a new native lm-eval run. A gate subset, including 10 items, is not a full 1,319-item evaluation.
- Single-seed training and small correlated probe sets limit inference. Bootstrap intervals describe uncertainty over evaluated items, not training-seed variability.

## Source Artifact Digests

All source files are identified by logical filenames; local absolute paths and timestamps are deliberately omitted.

| Source | SHA-256 |
|---|---|
| `group_A/dynamic_items.json` | `820575c79ca8a30b6e0114da4e516b9cbcb8dd91ea191ad5b171f937c34d56ad` |
| `group_A/gsm8k_gate_items.json` | `f3cbfc060d8f317cf45262d371bb29ad2fc8754cd2ec1c45724ffd8317e2b29a` |
| `group_A/run_manifest.json` | `1301491137df93897211413f4acfb03a9c3cd5ab797105aefa9dcf54481b9c67` |
| `group_A/static_items.json` | `450dae0f8355be009c73175766b592780b0b0946dc714dd10019e01174b89148` |
| `group_A/summary.json` | `6de969b1f7cd7f3148bbec71822cacabfca7b990fe5778f5eeaa591f68cde14a` |
| `group_B/dynamic_items.json` | `f200d63967d901adf9dcd18b753a19a78b3816be4d5fc5d6e46314ac8ef8e885` |
| `group_B/gsm8k_gate_items.json` | `8a7e27e0976dbdb74faf449498567d469441bc16639a0115b474cb8329f0ac9d` |
| `group_B/run_manifest.json` | `4c09cff915524c1423285e0f3c73eaa07127b89dda546255a66e927bef26f570` |
| `group_B/static_items.json` | `119bcc8803c4058a08e65329b07c83f96b70f5811560d2d78553fc4edeceaf89` |
| `group_B/summary.json` | `336d87103c2472931004bbb7d930468c080ffd704bf30dcc11dd223f8c4a908d` |
| `group_C/dynamic_items.json` | `f0262d9317ec406d58e573d2dd15b601f09b8c262f6b780597131e69b768a782` |
| `group_C/gsm8k_gate_items.json` | `3e69ce2315eb2951a64bf30391b6c916a90f85d79cbdac3a731f060dd167bff4` |
| `group_C/run_manifest.json` | `09d07da22766ca7984e45c0d078b15cd4f88481e4ec827c06d10ada440f3a9e1` |
| `group_C/static_items.json` | `2f5e3ba099d33b340a4026a4e2325f6bbe5a056d9b4189368307949ca321598f` |
| `group_C/summary.json` | `2ecfb85c0678bfe9799f643ebee34c445f7d5a5c880b12631d55955554e4a162` |

These results describe the preserved experiment; no adapter was retrained or selected using these evaluation scores.
