# Drafts on Two Clocks · Phase Plan

Working plan from kickoff (2026-12-04) to a **hard personal deadline of 2026-12-20** (individual competition).
Phase dates are tight on purpose: if a phase slips, cut optional items (marked *optional*), never the exit gates.
Each phase has a goal, tasks, deliverables and an **exit gate**. Do not start a phase until the gate of the
phase it depends on is passed. Update the **Status** column and the **Progress log** at the end of every
work session; this file plus `CLAUDE.md` is how a new session (human or Claude) picks up where we left off.

Source of truth for rules: [problem-statement.md](problem-statement.md) and [evaluation.md](evaluation.md).

---

## Status board

| Phase | Name | Target dates | Status |
|---|---|---|---|
| 0 | Repo setup and research | Dec 4 – Dec 5 | 🟨 in progress |
| 1 | Harness, oracle and baseline | Dec 5 – Dec 7 | ⬜ not started |
| 2 | Numerics study and T4 cost profile (exactness gate) | Dec 7 – Dec 9 | ⬜ not started |
| 3 | Engine core: batched decode and KV cache | Dec 9 – Dec 11 | ⬜ not started |
| 4 | Scheduler mechanism and ablation | Dec 11 – Dec 14 | ⬜ not started |
| 5 | Robustness and performance hardening | Dec 14 – Dec 15 | ⬜ not started |
| 6 | Official practice experiments | Dec 16 – Dec 16 | ⬜ not started |
| 7 | Report, README and submission | Dec 17 – Dec 19 | ⬜ not started |
| 8 | Live-check rehearsal and freeze | Dec 19 – Dec 20 | ⬜ not started |

Legend: ⬜ not started · 🟨 in progress · ✅ gate passed · ⛔ blocked

---

## Guiding principles

1. **Exactness first.** One wrong token makes the trace lose its 40 latency-eligible points and cuts the 30
   correctness points. Every optimization must be checked token-for-token against the oracle.
2. **Measure before deciding.** The FP16 numerics of batched or reshaped forwards on a T4 decide which
   mechanisms are safe (Phase 2). No mechanism is committed to before that data exists.
3. **One mechanism, cleanly switchable.** The ablation must change exactly one identified mechanism.
4. **p95 = max for n < 20.** We optimize the single worst TTFT (Burst) and the single worst stall (Pressure),
   while keeping makespan and Pressure TTFT within 125 % of the baseline.
5. **Target 2× over baseline.** Score per trace is `20 × min(1, B / 2T)`; parity gives half credit.
6. **Generalize, never fingerprint.** Decisions may use only arrived request lengths, queue state and cache
   state; never request IDs, release patterns or the practice traces' shape.

---

## Proposed repository layout

```text
README.md                  install, one-command reproduce, design entry points
submission.py              judge adapter: make_engine(context, variant)
requirements.txt           extra deps (likely empty)
report.pdf                 self-written report (Phase 7)
PHASES.md                  this plan
CLAUDE.md                  context for AI sessions
engine/
  model_runner.py          forward passes over context.target with our own KV cache
  kv_cache.py              cache allocation, slot ownership, freeing
  scheduler.py             step policy (the mechanism under test)
  engine.py                Engine.step(arrivals, emit): ties runner + scheduler
  baseline.py              reference target-only engine (spec in problem statement)
  oracle.py                per-request reference outputs (128-chunk prefill, greedy)
  counters.py              internal counters / per-step trace for analysis
harness/
  driver.py                practice replay: arrivals, trigger, warmup, clock, timestamps
  metrics.py               p95 TTFT, worst gap, makespan, exact fraction
  record.py                results/practice.json writer (required schema)
  workloads.py             loads public-inputs.json + synthetic stress traces
scripts/
  run_practice.py          THE reproduce command for results/practice.json
  numerics_study.py        Phase 2 experiments
tests/                     pytest: canary, metrics, scheduler logic, stress traces
notebooks/colab_run.ipynb  clone repo → setup → run on T4
docs/
  research-notes.md        learnings from reference projects
  numerics.md              Phase 2 findings and the decision they drive
  design.md                engine step, cache ownership, exactness argument
results/
  practice.json            required raw output
  runs/                    extra raw runs and traces
```

---

## Phase 0 · Repo setup and research (Dec 4 – Dec 5)

**Goal:** a repo on GitHub, a working Colab loop and a written understanding of how existing engines solve this.

Tasks
- [x] Initialize git, push to the private GitHub repo, add `.gitignore` (grown as files appear).
- [ ] Create the layout above with empty modules.
- [x] Add `CLAUDE.md` and keep this file updated.
- [ ] Colab loop: notebook that clones the repo, runs `benchmark/setup_t4.py`, runs `prepare_inputs.py`,
      loads Qwen2.5-1.5B FP16 at the pinned revision and does one forward.
- [ ] Local CPU loop: a tiny randomly initialized `Qwen2ForCausalLM` config for fast logic tests.
- [x] Study the references (see **References** below) and write `docs/research-notes.md`:
      how they schedule prefill vs decode, chunk sizes, KV layout, CUDA graphs, what applies to a T4 and
      to an 8-request cap, and what we will **not** copy (licence and attribution go in the report).
      ✅ First version written 2026-12-04.
- [ ] Ask the organizers (see Open questions): does a request with paused, cached KV count toward the 8 active
      slots; may scheduling use `output_tokens`; is emitting a token one `step` after it is host-ready allowed.

Deliverables: repo on GitHub, `docs/research-notes.md`, Colab notebook that loads the model.

**Exit gate:** from a fresh clone, you can open Colab on a T4, and get `T4 environment and Qwen2 import verified.`
plus one model forward, by following the README alone.

---

## Phase 1 · Harness, oracle and baseline (Dec 5 – Dec 7)

**Goal:** be able to run any engine on any trace and get trustworthy, scored, recorded numbers.

Tasks
- [ ] `oracle.py`: each request alone, 128-token prefill chunks, one-token decodes, greedy argmax with
      lowest-ID tie-break, EOS treated as a normal token, exactly `output_tokens` outputs.
- [ ] `baseline.py`: FIFO admission up to 8; each step decodes every decoding request (one forward each,
      admission order) then one 128-token chunk for the oldest prefilling request; first token from the
      final chunk's logits.
- [ ] `driver.py`: release due arrivals in time order (fixture order on ties); Pressure trigger at the first
      4th-token commit of a steady stream, then delayed offsets become absolute times; `steady` stripped
      before the engine sees requests; idle wait to next release; 90 s deadline; host monotonic clock;
      timestamp inside `emit`.
- [ ] Warmup: two requests (32 × token 17, 160 × token 21, 3 tokens each), then fresh engine + clock.
- [ ] Contract checks in the driver: exactly `output_tokens` per request, ≤ 8 commits per request per step,
      Python `int` tokens, no emits for unknown IDs.
- [ ] `metrics.py`: TTFT, nearest-rank p95 (`ceil(0.95·n)`), per-stream worst gap, makespan, exact fraction.
- [ ] `record.py`: `results/practice.json` with `environment` (gpu, torch, transformers, target_revision)
      and `workloads.{burst,pressure}.{baseline,optimized,ablation}.trials[3]` each holding
      `peak_allocated_mib`, `token_ids`, `scheduled_arrival_ms`, `commit_ms` keyed by request ID.
- [ ] Peak memory: `reset_peak_memory_stats()` after warmup / before each replay, read after.
- [ ] Tests: `adapter-canary.json` (expected `[5, 2, 0, 7]`), metric unit tests on hand-made timestamps.

Deliverables: baseline numbers for Burst and Pressure on a T4 (3 runs each), oracle outputs cached per trace.

**Exit gate:** baseline is 100 % exact vs oracle on both practice traces in 3/3 runs, and the JSON validates
against the required schema.

---

## Phase 2 · Numerics study and T4 cost profile — the exactness gate (Dec 7 – Dec 9)

**Goal:** know, with data, (a) which forward shapes reproduce the oracle's tokens on a T4 in FP16, and
(b) what each kind of forward costs, so the Phase 4 budget is chosen from measurements (Sarathi §4.3).

Exactness experiments (`scripts/numerics_study.py`, findings in `docs/numerics.md`)
- [ ] Batched decode of N requests (N = 2…8) vs single-request decode: same lengths, mixed lengths with
      padding + attention mask, and ORCA-style selective batching (batched linear layers, per-request attention).
- [ ] Prefill chunk sizes 32 / 64 / 128 / 256 / full vs the oracle's 128.
- [ ] Prefill chunk and decode tokens fused in one forward vs separate forwards.
- [ ] Multi-token verification (speculative-style, k = 2…8) vs one-token decode.
- [ ] Our own pre-sized (static) KV cache with masking vs HF dynamic cache; SDPA backends available on sm75.
- [ ] **CUDA-graph replay** of a single-request decode vs eager (expected identical).
- [ ] **Prefix KV reuse at 128-token boundaries** (KV and boundary logits copied from an earlier request) vs
      fresh prefill (expected identical; the public traces share prefixes heavily, see research notes).
- [ ] Workloads: both practice traces + ≥ 200 random prompts covering the full envelope (1–768 tokens,
      1–64 outputs, repeated / shared-prefix prompts).
- [ ] For each configuration: number of mismatched requests, first mismatch position, logit margin there.

Cost profile on the T4 (`docs/numerics.md`, second table)
- [ ] Step time of: single decode (eager / CUDA graph), batched decode N = 1…8, prefill chunk 32…768,
      prefill chunk + N decodes, at short and long contexts.
- [ ] Baseline per-step time breakdown on both practice traces (where do the worst TTFT and worst gap come from).

Deliverable: `docs/numerics.md` with both tables and a **decision**: which forward shapes the optimized
engine may use, which fallback keeps exactness if a shape is unsafe, and the measured cost model.

**Exit gate:** a written, data-backed decision recorded in `docs/numerics.md`.

---

## Phase 3 · Engine core: batched decode and KV cache (Dec 9 – Dec 11)

**Goal:** a correct engine whose per-step cost is much lower than the baseline's, within the Phase 2 rules.

Tasks
- [ ] `kv_cache.py`: preallocated cache (8 slots × max length 768 + 64), slot assignment on admission,
      release on completion, no prompt-derived state surviving `make_engine`.
- [ ] `model_runner.py`: prefill-chunk forward and decode forward using `context.target`'s layers with our
      cache; position IDs per request; attention masking that matches Phase 2's safe shapes.
- [ ] Batched decode across all decoding requests in one forward (if Phase 2 allows; else the fastest
      exact alternative it identified).
- [ ] Optional: CUDA graphs for the decode step (captured at warmup, per batch size) to cut T4 launch
      overhead. Only if Phase 2 confirms identical tokens.
- [ ] `counters.py`: per-step record (time, forward kind, tokens, batch size, queue length).
- [ ] Engine passes the canary, both practice traces and the random set with 100 % exactness.

**Exit gate:** engine with a simple scheduler is exact on all test traces and its per-step decode time is
measured and lower than the baseline's.

---

## Phase 4 · Scheduler mechanism and ablation (Dec 11 – Dec 14)

**Goal:** the mechanism we will defend in the report and live check.

Candidate mechanisms (choose with Phase 2 data; details in [docs/research-notes.md](docs/research-notes.md)):

1. **Stall-free step budget (Sarathi-Serve).** Each step always decodes every active stream first, then spends
   a bounded, profiled budget on prefill chunks. Targets Pressure worst gap. If fused forwards are not exact,
   keep the budget idea with separate forwards.
2. **Prefix KV reuse at 128-token boundaries (vLLM / `scheduler` rung-07).** Reuse KV and boundary logits from
   earlier requests in the same replay. Expected exact; cuts TTFT and prefill load. Public traces share
   prefixes heavily, and the private envelope says prompts may repeat or share prefixes.
3. **Work-aware admission and prefill order (FastServe-inspired).** Use the arrived prompt length and the
   known `output_tokens` to order admission and prefills (remaining-work aware) to cut worst TTFT under the
   8-request cap, while respecting the makespan guard.

Pick **one primary mechanism** for the ablation (the one we explain in the report and live check). The others
may stay enabled in both optimized and ablation, so the ablation still changes exactly one thing.

Tasks
- [ ] Choose the primary mechanism from Phase 2 data; record the decision in `docs/design.md`.
- [ ] Implement the policy in `scheduler.py` behind a single switch.
- [ ] Ablation = same engine, mechanism replaced by the fixed baseline policy (one 128-chunk per step after
      decodes). Exposed as `make_engine(ctx, "ablation")`.
- [ ] Sweep budget / chunk parameters on practice **and** synthetic traces (not only the public pair).
- [ ] Check guards on every sweep point: makespan ≤ 125 % baseline, Pressure TTFT ≤ 125 % baseline.
- [ ] Record one timestamped trace that shows the mechanism's effect (for report §4 and live check).

**Exit gate:** optimized beats baseline on both practice metrics, passes both guards, 100 % exact,
and the ablation is ≥ as slow as optimized on the metric the mechanism targets.

---

## Phase 5 · Robustness and performance hardening (Dec 14 – Dec 15)

**Goal:** survive any valid private trace.

Tasks
- [ ] Stress traces: 1-token prompts, 768-token prompts, non-aligned lengths, outputs of 1 and 64, 24 requests,
      > 8 queued, simultaneous and irregular arrivals up to 5000 ms, repeated / near-matching prompts,
      empty-`arrivals` steps, Pressure with 5 and 24 requests and steady outputs 12 and 64.
- [ ] Verify the 90 s deadline with margin on the heaviest valid trace.
- [ ] Verify fresh state on every `make_engine` call (run two replays back to back, compare).
- [ ] Optional optimizations if time allows and Phase 2 permits: whichever of the Phase 4 candidates were not
      built yet, and CUDA graphs if not done in Phase 3.
- [ ] Freeze parameters.

**Exit gate:** all stress traces exact; no crash, timeout or contract violation.

---

## Phase 6 · Official practice experiments (Dec 16 – Dec 16)

**Goal:** the measured evidence for the report.

Tasks
- [ ] `python scripts/run_practice.py --out results/practice.json` on a Colab T4: 3 trials × {baseline,
      optimized, ablation} × {burst, pressure}.
- [ ] Table: exact fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT, Pressure p95 worst gap, peak MiB.
- [ ] Plots: per-stream token timelines for Pressure, TTFT bars for Burst (matplotlib).
- [ ] Pick one win or regression and the counter/trace that explains it; pick one failure mode or limit.

**Exit gate:** `results/practice.json` committed and reproducible from a fresh Colab with the README command.

---

## Phase 7 · Report, README and submission (Dec 17 – Dec 19)

**Goal:** everything the judges grade outside the hidden replays.

Tasks
- [ ] **Report (3–5 pages), typed by you in your own words**: hypothesis, design (one full step, cache
      ownership, exactness), measurements, analysis, contributions (including reused code and AI-assisted
      coding). Claude can review for technical accuracy, but must not write the narrative.
- [ ] README: install, the one reproduce command, design entry points and file map.
- [ ] `requirements.txt` (empty if the supplied environment suffices).
- [ ] Make the repo public before the deadline; submit URL + full commit SHA.

**Exit gate:** a fresh clone at the submitted SHA reproduces `results/practice.json` with one command.

---

## Phase 8 · Live-check rehearsal and freeze (Dec 19 – Dec 20)

- [ ] Rehearse the 5-minute check: run a mini-trace (4 short burst + 4 steady + 2 long) with the optimized
      adapter, show timestamp records, confirm exactness.
- [ ] You can point to one scheduler decision in code and the counter that shows its effect.
- [ ] Code freeze; tag the submitted commit.

---

## Working agreement

- **Branches:** `main` is always runnable. One branch per phase or sub-task (`phase1/driver`,
  `phase2/numerics`, …), merged when its tests pass.
- **Commits:** one commit per completed sub-task, conventional style (`feat(engine): …`, `test: …`,
  `docs(numerics): …`, `exp: …`).
- **GPU runs:** develop on CPU with the tiny model, then pull the branch in Colab and run on the T4. Commit raw
  results under `results/runs/<date>-<what>.json`, never only screenshots.
- **End of every session:** tick boxes above, update the status board, add a line to the progress log.

---

## References

All references live **outside this repo** in `../Refrences/` (absolute: `/home/priyanshu/projects/Refrences/`)
and are not committed. Recreate it on another machine with:

```bash
cd .. && mkdir -p Refrences && cd Refrences
git clone git@github.com:microsoft/sarathi-serve.git
git clone git@github.com:GuyOnWifi/scheduler.git
# + copy the four PDFs below
```

They are for **ideas and design reasoning**. Our engine is our own code. Anything we reuse or adapt is credited in
`docs/research-notes.md` and in the report's Contributions section.

### Papers

| Short name | File | Paper | Key idea for us |
|---|---|---|---|
| **ORCA** | `ORCA.pdf` | Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22) | Iteration-level scheduling (continuous batching): reschedule every step and let new requests join a running decode batch. "Selective batching": batch the non-attention ops, run attention per request. |
| **vLLM** | `vLLM.pdf` | Efficient Memory Management for LLM Serving with PagedAttention (SOSP '23) | Block/paged KV cache, block tables, prefix sharing. Mostly relevant to cache management and prefix reuse; memory is not our bottleneck (8 requests × ≤ 832 tokens). |
| **Sarathi-Serve** | `SarthiServe.pdf` | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI '24) | **Chunked prefill + stall-free batching**: each iteration has a token budget; ongoing decodes are always included, and prefill chunks fill the rest. Directly addresses the Pressure benchmark (decode stalls caused by long prefills). **Primary reference.** |
| **FastServe** | `FastServe.pdf` | Fast Distributed Inference Serving for LLMs (preemptive scheduling, skip-join MLFQ) | Preemptive, length-aware priority scheduling to reduce queueing and head-of-line blocking. Relevant to admission order and Burst worst TTFT. |

### Code

| Repo | Path | Licence | What to look at |
|---|---|---|---|
| **sarathi-serve** (microsoft) | `../Refrences/sarathi-serve` | Apache-2.0 (reuse allowed with attribution) | `sarathi/core/scheduler/sarathi_scheduler.py`: token-budget scheduler; `_get_seq_next_num_prefill_tokens` (chunk size = budget − tokens already batched) and the optional dynamic chunk schedule (`low_chunk_size` → `high_chunk_size`). Siblings for comparison: `orca_scheduler.py`, `vllm_scheduler.py`, `simple_chunking_scheduler.py`, `faster_transformer_scheduler.py`. Cache: `sarathi/core/block_space_manager/`. Metrics: `sarathi/metrics/`. |
| **scheduler** (GuyOnWifi, Qwen3-0.6B engine built step by step) | `../Refrences/scheduler` | **No LICENSE file**: read for ideas only, do not copy code | One git tag per optimization; diff them to see each one in isolation: `rung-02-kv-cache`, `rung-03-continuous`, `rung-04-chunked`, `rung-05-flash-attn`, `rung-06-paged`, `rung-07-prefix`, `rung-08-graphs`, `rung-09-overlap`, `rung-10-compile`. Files: `engine.py` (`ChunkedRaggedPaged.schedule`/`step`), `model/kv_cache.py`, `model/batch_meta.py`, `model/attention.py`, `bench/driver.py`, `bench/metrics.py`. Write-up: easonhuang.dev/blog/llm_inference_engine. Its README results table shows how much each rung moved TTFT / ITL. |

### T4 caveats (read before borrowing anything)
- Sarathi-Serve was built for A100/H100 with custom kernels; it is **not runnable on a T4**. Use it for scheduler logic, not as a runtime.
- `scheduler` uses FlashAttention and bf16 on an RTX 3060. **FlashAttention 2 needs sm80+; the T4 is sm75 and has no bf16.** We use FP16 and PyTorch SDPA.
- Both check correctness against Hugging Face only loosely. We need **token-exact** match with a 128-chunk single-request oracle, so every borrowed idea must pass the Phase 2 numerics checks.

### Which reference to use in which phase

| Phase | Read / study | Question to answer |
|---|---|---|
| 0 Research | All four papers (abstract, design, evaluation); `scheduler` README + blog | Which ideas fit 1 GPU, ≤ 8 active requests, ≤ 768-token prompts and exact greedy output? |
| 1 Harness / baseline | `scheduler/bench/driver.py`, `bench/metrics.py`; `sarathi/metrics/` | How do they timestamp tokens and compute TTFT / ITL percentiles? |
| 2 Numerics | `scheduler` tags `rung-03` → `rung-05` (how batching / ragged tensors change the forward); Sarathi paper section on chunking overhead | Which batch shapes change results, and what does chunking cost per step? |
| 3 Engine core | ORCA (iteration-level scheduling, selective batching); `scheduler` `model/kv_cache.py`, `batch_meta.py`, tags `rung-02`, `rung-03`, `rung-08-graphs` | How to lay out the KV cache and batch decodes; whether CUDA graphs are worth it on a T4 |
| 4 Scheduler mechanism | **Sarathi-Serve paper + `sarathi_scheduler.py`** (token budget, stall-free batching); FastServe (priority / preemption for TTFT); `scheduler` `rung-04-chunked`, `engine.py` `schedule()` | How to pick per-step prefill budget and admission order to cut both worst TTFT and worst decode gap |
| 5 Hardening | vLLM paper (prefix sharing); `scheduler` `rung-07-prefix`, `rung-09-overlap` | Is prefix reuse or CPU/GPU overlap safe and worth adding? |
| 6 Experiments | Sarathi-Serve and `scheduler` evaluation sections | How they present latency trade-offs and ablations |
| 7 Report | All four papers for related-work citations | Correct attribution of the ideas we used |

---

## Open questions

- Official submission deadline from the event announcement (we finish by Dec 20 regardless).
- For organizers: does a paused request that keeps its KV count toward the 8 active requests? May scheduling
  use the `output_tokens` field? Is emitting a token during the next `step` call (overlap scheduling) allowed?

---

## Progress log

| Date | Phase | What was done | Next step |
|---|---|---|---|
| 2026-12-04 | 0 | Read the kit, wrote this phase plan | Share repo link and reference projects; start Phase 0 |
| 2026-12-04 | 0 | Git set up and pushed; added References section (4 papers, 2 repos) with a per-phase mapping | Discuss the plan, then start Phase 0 tasks |
| 2026-12-04 | 0 | Studied references, wrote `docs/research-notes.md`; found heavy prefix sharing in public traces; expanded Phase 2 (cost profile, CUDA graphs, prefix reuse) and listed 3 candidate mechanisms in Phase 4 | Repo skeleton, Colab loop, organizer questions |
| 2026-12-04 | 0 | Individual competition; deadline moved to Dec 20; phases re-dated | Phase 0 tasks |
