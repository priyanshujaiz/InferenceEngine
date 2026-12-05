# InferenceEngine · Drafts on Two Clocks

A local inference engine for Qwen2.5-1.5B (FP16) on one NVIDIA T4 that streams exact greedy tokens while
balancing time-to-first-token against stalls in running streams.

> Work in progress. Install, the one-command practice reproduction and the design overview are added as the
> engine is built.

## Layout

```text
submission.py        judge adapter: make_engine(context, variant)
engine/              inference engine (model runner, KV cache, scheduler, baseline, oracle)
harness/             practice harness (model loading, replay driver, metrics, results)
scripts/             entry points, run from the repo root as `python -m scripts.<name>`
tests/               pytest suite
notebooks/           Colab T4 runner
benchmark/           organizer setup and input-preparation scripts
```

## Run on a Colab T4

1. Create a fine-grained GitHub token with read-only **Contents** access to this repository.
2. Open [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb) in Colab and select **Runtime → Change runtime
   type → T4 GPU**.
3. Add a Colab secret `GH_TOKEN` (🔑 panel) with that token and allow notebook access.
4. Run all cells. The notebook checks for a T4, clones the repo, installs the pinned environment
   (`benchmark/setup_t4.py`), tokenizes the public workloads to `/content/public-inputs.json` and runs
   `python -m scripts.smoke_test`, which ends with `SMOKE TEST OK`.

## Local CPU tests

Logic tests use a tiny, randomly initialized Qwen2 ([harness/tiny.py](harness/tiny.py)) and need no GPU:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers==5.15.1 pytest
.venv/bin/python -m pytest -q tests
```

Pinned stack: torch 2.12.0+cu126, transformers 5.15.1, target `Qwen/Qwen2.5-1.5B` at revision
`8faed761d45a263340a0528343f099c05c9a4323`.
