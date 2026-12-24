# InferenceEngine · Drafts on Two Clocks

An exact-output inference engine for Qwen2.5-1.5B (FP16) on one NVIDIA T4. It streams the same greedy tokens as
the reference one-request-at-a-time engine and is faster on both benchmark families. The main mechanism is
**reuse**: KV and output computed earlier in a replay is copied, not recomputed.

## Install

The supplied judge environment is sufficient: torch 2.12.0+cu126, transformers 5.15.1, and the target
`Qwen/Qwen2.5-1.5B` at revision `8faed761d45a263340a0528343f099c05c9a4323`. `requirements.txt` is therefore
empty. On a fresh Colab T4, install the pinned stack with the organizer script:

```bash
git clone <this repository> InferenceEngine && cd InferenceEngine
python benchmark/setup_t4.py
```

## Reproduce `results/practice.json`

From the repository root, on a T4:

```bash
python -m scripts.run_practice
```

This one command:
- tokenizes `public-workloads.json` to `public-inputs.json` if that file is missing, using the organizer converter
  in `benchmark/prepare_inputs.py` and the pinned tokenizer;
- runs both public workloads for 3 trials;
- in each trial, runs the baseline, optimized and ablation variants in turn, rotating their order per trial so no
  variant always runs on the hottest GPU;
- for each run, warms up with the two brief-specified requests, then replays with a fresh engine and timestamps
  every commit;
- checks every token against the oracle (each request alone, 128-token chunks, one-token decodes);
- writes `results/practice.json`, replacing any earlier file. It ends with `ALL EXACT`.

It takes about 10 minutes on a T4, including computing the oracle. The same command runs in section 6 of the Colab
notebook [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb), which also clones the repository and installs the
pinned stack.

The committed [results/practice.json](results/practice.json) came from this command on a Colab T4. Its summary
table is [results/figures/practice-table.md](results/figures/practice-table.md). The figures in
[results/figures/](results/figures/) are made by `python -m scripts.report_figures`, which needs matplotlib. That
script is for the report only and is not an engine dependency.

## Judge adapter

[submission.py](submission.py) exports `make_engine(context, variant)` for `"optimized"` and `"ablation"`. Every
call returns a fresh `engine.engine.Engine`: its queue, KV caches and prefix store start empty. Only per-process
resources are kept between calls: the forward pass over `context.target`'s weights, the CUDA graphs and the CUDA
streams. They hold no request state, and the graphs' static buffers are zeroed on every call. The variants' settings are in [engine/config.py](engine/config.py). The ablation differs in
exactly one mechanism: `reuse` is off.

## Design entry points

One engine step is [`Engine.step`](engine/engine.py). It runs in this order:

1. Queue the arrivals.
2. Admit requests FIFO into up to 8 slots. Admission allocates each request's KV cache and copies any stored
   prompt prefix.
3. Commit any known outputs of exact repeats.
4. Ask the scheduler for the work: decode every request that is already decoding, plus one prefill chunk for the
   oldest request still prefilling. A whole one-token prompt is instead computed beside the decodes by a graph
   decoder (its prefill is the same arithmetic as a decode at position 0).
5. Run the decodes (and one-token prompts) concurrently, one CUDA stream each, and emit each token as soon as it is
   on the host.
6. Run the prefill chunk. Register each chunk boundary in the prefix store, and emit a first token when a final
   chunk completes.
7. Retire finished requests. Their KV is released, or kept in the bounded prefix store.

| File | Role |
|---|---|
| [engine/engine.py](engine/engine.py) | the engine: one `step(arrivals, emit)`; request state, reuse, emission, counters |
| [engine/scheduler.py](engine/scheduler.py) | `TwoClock` policy: admission and what each step runs (it never executes) |
| [engine/kv_cache.py](engine/kv_cache.py) | KV ownership: `CacheManager` (one pre-sized cache per live request), `PrefixStore` (chunk-aligned prefixes, outputs of repeated prompts, LRU-bounded) |
| [engine/backend.py](engine/backend.py) | exact execution: prefill chunks and concurrent one-token decodes |
| [engine/model.py](engine/model.py) | our Qwen2 forward over the target's weights, bit-identical to Hugging Face's (SDPA) at the oracle's shapes |
| [engine/graphs.py](engine/graphs.py) | piecewise CUDA graphs: per-request decode, and prefill chunks of every exact length 1–128 (no padding) |
| [engine/runtime.py](engine/runtime.py) | per-process resources (forward, graphs, streams) shared by engines; no request state |
| [engine/config.py](engine/config.py) | variant settings and the switches that were measured and turned off |
| [engine/counters.py](engine/counters.py) | per-step and per-request counters (decodes, chunks, reused tokens, step times) |
| [engine/baseline.py](engine/baseline.py), [engine/oracle.py](engine/oracle.py) | the brief's baseline engine and reference outputs |

**How exactness is kept.** Every forward uses one request and the oracle's shapes: 128-token prefill chunks
(shorter at the end of a prompt) and one-token decodes. CUDA graphs and streams change how kernels are launched,
not which kernels run. Reuse copies KV that the same exact forwards computed, so greedy output is unchanged. EOS is
an ordinary token, and every request gets exactly `output_tokens` tokens. Each new execution path was checked bit
for bit against the eager forward on the T4: logits, argmax and KV.

## Other entry points

| Path | What it is |
|---|---|
| [harness/](harness/) | practice harness: model loading, replay driver (the brief's contract), judge metrics, `practice.json` writer, synthetic traces and the fixed evaluation suite |
| `python -m scripts.run_suite` | real-engine suite: 13 Burst and 10 Pressure hard cases, plus the public pair with `--inputs public-inputs.json`; exactness, judge-style ratios, both guards |
| `python -m scripts.robustness` | edge, unseen and heaviest valid traces; fresh state across `make_engine` calls; memory |
| `python -m scripts.smoke_test` | loads the target and runs one forward (`SMOKE TEST OK`) |
| `python -m scripts.canary` | official Qwen canary ([public-oracle.json](public-oracle.json)): oracle, baseline, optimized and ablation against the organizers' 4 T4 tokens (`CANARY OK`) |
| `scripts/*_study.py` | the measurements behind each design decision (numerics, graphs, streams, prefill, speculation) |
| [tests/](tests/) | pytest; CPU-only with a tiny random Qwen2 ([harness/tiny.py](harness/tiny.py)) |

## Local CPU tests

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers==5.15.1 pytest
.venv/bin/python -m pytest -q tests
```

## Credits

Ideas from published work, re-implemented here; no code was copied from these projects:
- Sarathi-Serve: chunked prefill under a step budget, measured and left off.
- FastServe: preempting a request after its first token, measured and left off.

`benchmark/` and `public-workloads.json` are the organizer's participant kit. The report
([report.pdf](report.pdf)) lists contributions and AI-assisted coding.
