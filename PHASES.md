# Drafts on Two Clocks · Phase Plan

Working plan from kickoff (2026-12-04) to submission (target: **2026-12-31**).
Each phase has a goal, tasks, deliverables and an **exit gate**. Do not start a phase until the gate of the
phase it depends on is passed. Update the **Status** column and the **Progress log** at the end of every
work session; this file plus `CLAUDE.md` is how a new session (human or Claude) picks up where we left off.

Source of truth for rules: [problem-statement.md](problem-statement.md) and [evaluation.md](evaluation.md).

---

## Status board

| Phase | Name | Target dates | Status |
|---|---|---|---|
| 0 | Repo setup and research | Dec 4 – Dec 6 | ⬜ not started |
| 1 | Harness, oracle and baseline | Dec 6 – Dec 10 | ⬜ not started |
| 2 | Numerics study (exactness gate) | Dec 10 – Dec 12 | ⬜ not started |
| 3 | Engine core: batched decode and KV cache | Dec 12 – Dec 17 | ⬜ not started |
| 4 | Scheduler mechanism and ablation | Dec 17 – Dec 21 | ⬜ not started |
| 5 | Robustness and performance hardening | Dec 21 – Dec 24 | ⬜ not started |
| 6 | Official practice experiments | Dec 24 – Dec 26 | ⬜ not started |
| 7 | Report, README and submission | Dec 26 – Dec 30 | ⬜ not started |
| 8 | Live-check rehearsal and freeze | Dec 30 – Dec 31 | ⬜ not started |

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
report.pdf                 team-written report (Phase 7)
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

## Phase 0 · Repo setup and research (Dec 4 – Dec 6)

**Goal:** a shared repo, a working Colab loop and a written understanding of how existing engines solve this.

Tasks
- [ ] Initialize git, push to the private GitHub repo, add `.gitignore` (models, `public-inputs.json`, caches).
- [ ] Create the layout above with empty modules.
- [ ] Add `CLAUDE.md` and keep this file updated.
- [ ] Colab loop: notebook that clones the repo, runs `benchmark/setup_t4.py`, runs `prepare_inputs.py`,
      loads Qwen2.5-1.5B FP16 at the pinned revision and does one forward.
- [ ] Local CPU loop: a tiny randomly initialized `Qwen2ForCausalLM` config for fast logic tests.
- [ ] Study the 1–2 reference projects (to be shared) and write `docs/research-notes.md`:
      how they schedule prefill vs decode, chunk sizes, KV layout, CUDA graphs, what applies to a T4 and
      to an 8-request cap, and what we will **not** copy (licence and attribution go in the report).

Deliverables: repo on GitHub, `docs/research-notes.md`, Colab notebook that loads the model.

**Exit gate:** a teammate can clone, open Colab on a T4, and get `T4 environment and Qwen2 import verified.`
plus one model forward, by following the README alone.

---

## Phase 1 · Harness, oracle and baseline (Dec 6 – Dec 10)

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

## Phase 2 · Numerics study — the exactness gate (Dec 10 – Dec 12)

**Goal:** know, with data, which forward shapes reproduce the oracle's tokens on a T4 in FP16.

Experiments (`scripts/numerics_study.py`, findings in `docs/numerics.md`)
- [ ] Batched decode of N requests (N = 2…8) vs single-request decode: same lengths, mixed lengths with
      padding + attention mask, mixed lengths without padding (varlen-style).
- [ ] Prefill chunk sizes 32 / 64 / 128 / 256 / full vs the oracle's 128.
- [ ] Prefill chunk and decode tokens fused in one forward vs separate forwards.
- [ ] Multi-token verification (speculative-style, k = 2…8) vs one-token decode.
- [ ] SDPA backend choices available on sm75 (math vs memory-efficient), our own KV cache vs HF cache.
- [ ] Workloads: both practice traces + ≥ 200 random prompts covering the full envelope (1–768 tokens,
      1–64 outputs, repeated / shared-prefix prompts).
- [ ] For each configuration: number of mismatched requests, first mismatch position, logit margin there.

Deliverable: `docs/numerics.md` with a table and a **decision**: which batching / chunking shapes the
optimized engine is allowed to use, and which fallback keeps exactness if none are safe.

**Exit gate:** a written, data-backed decision the whole team agrees on.

---

## Phase 3 · Engine core: batched decode and KV cache (Dec 12 – Dec 17)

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

## Phase 4 · Scheduler mechanism and ablation (Dec 17 – Dec 21)

**Goal:** the mechanism we will defend in the report and live check.

Working hypothesis (to confirm with data; refine after reading reference projects):
a **stall-aware step budget** — each step always decodes every active stream, then spends a bounded
token budget on prefill chunks (smallest chunk shape that Phase 2 marks exact), with admission and prefill
order chosen from arrived lengths and queue state to cut worst TTFT without breaking the makespan guard.

Tasks
- [ ] Implement the policy in `scheduler.py` behind a single switch.
- [ ] Ablation = same engine, mechanism replaced by the fixed baseline policy (one 128-chunk per step after
      decodes). Exposed as `make_engine(ctx, "ablation")`.
- [ ] Sweep budget / chunk parameters on practice **and** synthetic traces (not only the public pair).
- [ ] Check guards on every sweep point: makespan ≤ 125 % baseline, Pressure TTFT ≤ 125 % baseline.
- [ ] Record one timestamped trace that shows the mechanism's effect (for report §4 and live check).

**Exit gate:** optimized beats baseline on both practice metrics, passes both guards, 100 % exact,
and the ablation is ≥ as slow as optimized on the metric the mechanism targets.

---

## Phase 5 · Robustness and performance hardening (Dec 21 – Dec 24)

**Goal:** survive any valid private trace.

Tasks
- [ ] Stress traces: 1-token prompts, 768-token prompts, non-aligned lengths, outputs of 1 and 64, 24 requests,
      > 8 queued, simultaneous and irregular arrivals up to 5000 ms, repeated / near-matching prompts,
      empty-`arrivals` steps, Pressure with 5 and 24 requests and steady outputs 12 and 64.
- [ ] Verify the 90 s deadline with margin on the heaviest valid trace.
- [ ] Verify fresh state on every `make_engine` call (run two replays back to back, compare).
- [ ] Optional optimizations if time allows and Phase 2 permits: prefix reuse within a replay, CUDA graphs.
- [ ] Freeze parameters.

**Exit gate:** all stress traces exact; no crash, timeout or contract violation.

---

## Phase 6 · Official practice experiments (Dec 24 – Dec 26)

**Goal:** the measured evidence for the report.

Tasks
- [ ] `python scripts/run_practice.py --out results/practice.json` on a Colab T4: 3 trials × {baseline,
      optimized, ablation} × {burst, pressure}.
- [ ] Table: exact fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT, Pressure p95 worst gap, peak MiB.
- [ ] Plots: per-stream token timelines for Pressure, TTFT bars for Burst (matplotlib).
- [ ] Pick one win or regression and the counter/trace that explains it; pick one failure mode or limit.

**Exit gate:** `results/practice.json` committed and reproducible from a fresh Colab with the README command.

---

## Phase 7 · Report, README and submission (Dec 26 – Dec 30)

**Goal:** everything the judges grade outside the hidden replays.

Tasks
- [ ] **Report (3–5 pages), typed by the team in its own words**: hypothesis, design (one full step, cache
      ownership, exactness), measurements, analysis, contributions (including reused code and AI-assisted
      coding). Claude can review for technical accuracy, but must not write the narrative.
- [ ] README: install, the one reproduce command, design entry points and file map.
- [ ] `requirements.txt` (empty if the supplied environment suffices).
- [ ] Make the repo public before the deadline; submit URL + full commit SHA.

**Exit gate:** a fresh clone at the submitted SHA reproduces `results/practice.json` with one command.

---

## Phase 8 · Live-check rehearsal and freeze (Dec 30 – Dec 31)

- [ ] Rehearse the 5-minute check: run a mini-trace (4 short burst + 4 steady + 2 long) with the optimized
      adapter, show timestamp records, confirm exactness.
- [ ] Each team member can point to one scheduler decision in code and the counter that shows its effect.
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

## Reference projects (to be added)

| Project | Link | What we learn from it | Notes in |
|---|---|---|---|
| _TBD_ | | | `docs/research-notes.md` |
| _TBD_ | | | `docs/research-notes.md` |

---

## Open questions

- Exact submission deadline from the event announcement (plan assumes Dec 31).
- Team size and who owns which phases.
- Which reference projects we study.

---

## Progress log

| Date | Phase | What was done | Next step |
|---|---|---|---|
| 2026-12-04 | 0 | Read the kit, wrote this phase plan | Share repo link and reference projects; start Phase 0 |
