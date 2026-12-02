# Stage 1: Reproducible text-only smoke test

This directory contains only project-authored code, data, and evidence. The
upstream Data-Juicer source tree remains unmodified.

## Scope

- Upstream: Data-Juicer `v1.6.3` at commit
  `b5fb99b8b4b7cc34a49e79e7f7cf0f48ddb7d26c`
- Runtime: WSL2, Python 3.12, environment at
  `$HOME/.virtualenvs/data-juicer-clean`
- Recipe: character-length filtering followed by exact MD5 text deduplication
- Input: 100 deterministic synthetic records
- Expected output: 90 records

The 100 inputs contain 90 valid unique texts, 5 exact duplicate texts, and 5
texts shorter than the configured minimum. No model, API, GPU, Ray, Spark,
image, audio, or video extra is used.

## Environment setup

The virtual environment lives on WSL's native filesystem. Create or rebuild it
without installing the Data-Juicer extras:

```bash
uv venv --python 3.12 "$HOME/.virtualenvs/data-juicer-clean"
uv pip install \
  --python "$HOME/.virtualenvs/data-juicer-clean/bin/python" \
  --requirement custom_pipeline/requirements-stage1.lock
```

`Pillow` is the only image-related package in the lock because the upstream
`data_juicer/__init__.py` imports it unconditionally. No vision extra or image
operator dependency is installed.

## Reproduce

Run these commands from the repository root inside WSL:

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python custom_pipeline/scripts/generate_smoke_data.py
python custom_pipeline/scripts/run_stage1_smoke.py
python custom_pipeline/scripts/verify_smoke.py
```

The verifier writes machine-readable evidence to
`custom_pipeline/evidence/stage1_smoke_summary.json`.

## Why the custom runner is required

At upstream `v1.6.3`, importing the default executor facade eagerly imports the
Ray executor, even when a recipe sets `executor_type: default`. In addition,
all operator `run()` methods call a model cleanup function that dereferences
`torch.cuda`, including model-free CPU operators. Both paths trigger automatic
installation of heavy packages.

`run_stage1_smoke.py` keeps the project boundary explicit: it accepts only the
two operators in `configs/stage1_smoke.yaml`, imports their upstream classes,
runs their unmodified length-filter and MD5-deduplication logic on a Hugging
Face Dataset, and makes the irrelevant model-cache cleanup hook a no-op. It
does not copy or reimplement either operator.
