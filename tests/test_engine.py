"""Phase 3 engine: baseline scheduling semantics, exactness, KV ownership and isolation between make_engine calls."""

import random

import pytest
import torch

import submission
from engine.baseline import BaselineEngine
from engine.engine import Engine
from engine.scheduler import TwoClock
from engine.oracle import oracle_for_requests
from harness.driver import replay
from harness.tiny import tiny_context
from tests.test_baseline import random_trace


def by_step(requests, steps):
    """Spread requests over step indices (deterministic) to drive engines without a clock."""
    rng = random.Random(len(requests))
    schedule = {}
    for r in requests:
        schedule.setdefault(rng.choice(steps), []).append(r)
    return schedule


def run_steps(engine, schedule, total_steps):
    log = []
    for i in range(total_steps):
        emitted = []
        engine.step([dict(r) for r in schedule.get(i, [])], lambda rid, tok: emitted.append((rid, tok)))
        log.append(emitted)
    return log


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_per_step_emits_identical_to_baseline(seed, overlap):
    """Same requests, same tokens, same order, in every step: Phase 3 preserves the baseline's semantics, and
    prefill concurrency changes only where the chunk runs, not what a step emits."""
    ctx = tiny_context()
    requests = random_trace(seed)
    schedule = by_step(requests, [0, 0, 0, 1, 3, 7, 20])
    total = 400
    ours = run_steps(Engine(ctx, TwoClock(), prefix_reuse=False, prefill_overlap=overlap), schedule, total)
    ref = run_steps(BaselineEngine(ctx), schedule, total)
    assert ours == ref
    assert sum(len(s) for s in ours) == sum(r["output_tokens"] for r in requests)


def test_exact_on_random_trace_and_kv_released():
    ctx = tiny_context(dtype=torch.float16)
    requests = random_trace(2, n=16)
    engine = submission.make_engine(ctx, "optimized")
    trial = replay(engine, requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)
    assert len(engine.kv) == 0 and engine.active == [] and engine.queue == []
    assert len(engine.counters.steps) == trial.steps
    assert sum(s.admitted for s in engine.counters.steps) == len(requests)
    assert max(s.active for s in engine.counters.steps) == 8


def test_stress_shapes_exact():
    """1-token and 768-token prompts, 1 and 64 output tokens, 24 requests (16 queued at once)."""
    ctx = tiny_context()
    rng = random.Random(5)
    lengths = [1, 768, 128, 129, 1, 768] + [rng.randint(1, 768) for _ in range(18)]
    requests = [{"request_id": f"x{i}", "arrival_ms": 0, "prompt_ids": [rng.randrange(151_000) for _ in range(n)],
                 "output_tokens": rng.choice([1, 64, 2, 17])} for i, n in enumerate(lengths)]
    trial = replay(submission.make_engine(ctx, "ablation"), requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)


def test_pressure_shape_exact():
    ctx = tiny_context()
    rng = random.Random(1)
    steady = [{"request_id": f"s{i}", "arrival_ms": 0, "prompt_ids": [rng.randrange(1000) for _ in range(128)],
               "output_tokens": 12, "steady": True} for i in range(4)]
    longs = [{"request_id": f"p{i}", "arrival_ms": off, "prompt_ids": [rng.randrange(1000) for _ in range(768)],
              "output_tokens": 4} for i, off in enumerate([0, 0, 15.5, 30])]
    trial = replay(submission.make_engine(ctx, "optimized"), steady + longs, pressure=True)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", steady + longs)


def test_make_engine_isolation():
    """An abandoned half-finished engine must not affect the next one: fresh queue, KV and counters, reset shared
    buffers, exact output."""
    ctx = tiny_context()
    requests = random_trace(3, n=10)
    first = submission.make_engine(ctx, "optimized")
    for _ in range(5):  # leave it mid-replay with live KV and dirty decoder buffers
        first.step([dict(r) for r in requests] if not first.counters.steps else [], lambda *_: None)
    assert len(first.kv) > 0

    def shared_buffers(rt):
        chunk = rt._chunk_graphs  # prefill_graphs is on in both variants
        assert chunk is not None
        return [b for d in rt.decoders for b in [d.ids, d.pos, *d.attn_out]] + [
            b for b in (chunk.ids, chunk.pos, chunk.h, chunk.cos, chunk.sin, chunk.q, chunk.k, chunk.v,
                        chunk.attn_out, chunk.logits) if b is not None]

    assert any(b.any() for b in shared_buffers(first.runtime))  # dirty from the abandoned replay

    second = submission.make_engine(ctx, "optimized")
    assert second.runtime is first.runtime  # compiled resources are shared
    assert all(not b.any() for b in shared_buffers(second.runtime))  # zeroed by make_engine itself
    assert second.kv is not first.kv and len(second.kv) == 0 and second.queue == [] and second.active == []
    assert second.counters.steps == []
    trial = replay(second, requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)


def test_new_kv_is_zero_filled_and_fixed_capacity():
    ctx = tiny_context()
    engine = Engine(ctx, TwoClock())  # one chunk per step
    engine.step([{"request_id": "a", "arrival_ms": 0, "prompt_ids": [3] * 200, "output_tokens": 5}], lambda *_: None)
    cache = engine.kv.get("a")
    assert cache.capacity == 205 and cache.length == 128
    ptrs = [t.data_ptr() for t in cache.k + cache.v]
    assert not cache.k[0][:, :, 128:].any()  # never-written positions are zeros, not recycled memory
    for _ in range(3):
        engine.step([], lambda *_: None)
    assert [t.data_ptr() for t in cache.k + cache.v] == ptrs  # stable addresses for the request's lifetime


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        submission.make_engine(tiny_context(), "fast")


# ---- Phase 4: prefix reuse, yield, budget ---------------------------------------------------------------------

def reuse_trace(seed=7):
    """Repeats (also after the original completed), aligned and unaligned shared prefixes, near matches."""
    rng = random.Random(seed)
    a, b, c = ([rng.randrange(151_000) for _ in range(n)] for n in (300, 256, 129))
    reqs = [("r0", 0, a, 3), ("r1", 0, b, 20), ("r2", 0, c, 2),
            ("r3", 0, list(a), 4),  # exact repeat while the original is live
            ("r4", 0, a[:256] + [5, 6, 7], 3),  # aligned shared prefix (256), new tail
            ("r5", 0, a[:200], 3),  # shared but unaligned: only 128 reusable
            ("r6", 0, b[:128], 3),  # whole prompt = aligned prefix of a longer one: first token from the boundary
            ("r7", 0, c[:128] + [c[128] ^ 1], 3),  # near match
            ("r8", 0, list(c), 3)]  # repeat of r2 (r2 finishes early)
    return [{"request_id": i, "arrival_ms": t, "prompt_ids": p, "output_tokens": o} for i, t, p, o in reqs]


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("policy", [dict(), dict(budget_ms=120, force_every=2), dict(yield_first=True),
                                    dict(budget_ms=60, force_every=3, yield_first=True)])
def test_policies_with_prefix_reuse_exact(policy, overlap):
    ctx = tiny_context()
    requests = reuse_trace()
    engine = Engine(ctx, TwoClock(**policy), prefill_overlap=overlap)
    trial = replay(engine, requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)
    reused = sum(s.reused_tokens for s in engine.counters.steps)
    assert reused >= 300 + 256 + 128 + 128 + 128  # r3, r4, r5, r6 (whole), r7 at least
    assert engine.active == [] and engine.paused == [] and len(engine.kv) == 0


def test_repeat_after_completion_uses_retained_kv():
    ctx = tiny_context()
    rng = random.Random(3)
    p = [rng.randrange(151_000) for _ in range(256)]
    engine = Engine(ctx, TwoClock(), output_reuse=False)  # prefix reuse only
    log = run_steps(engine, {0: [{"request_id": "a", "arrival_ms": 0, "prompt_ids": p, "output_tokens": 2}]}, 4)
    assert len(engine.active) == 0 and engine.store.retained_bytes() > 0
    emitted = []
    engine.step([{"request_id": "b", "arrival_ms": 0, "prompt_ids": list(p), "output_tokens": 2}],
                lambda rid, tok: emitted.append(tok))
    assert emitted == [log[1][0][1]]  # first token straight from the stored boundary, same as a's
    assert engine.counters.steps[-1].reused_tokens == 256 and engine.counters.steps[-1].prefill_chunks == 0
    assert engine.counters.steps[-1].chunks_skipped == 2 and engine.counters.steps[-1].output_reused == 0


@pytest.mark.parametrize("trace", ["identical_pair", "reuse_trace"])
def test_chunk_counter_counts_only_computed_chunks(trace):
    """Per-step `prefill_chunks` counts chunks that ran: with reuse on, run + skipped equals the ablation's chunks.
    In the identical pair the second prompt is planned for a chunk but wholly copied at its turn (no forward)."""
    ctx = tiny_context()
    if trace == "identical_pair":
        p = [random.Random(11).randrange(151_000) for _ in range(256)]
        requests = [{"request_id": r, "arrival_ms": 0, "prompt_ids": list(p), "output_tokens": 3} for r in "ab"]
    else:
        requests = reuse_trace()
    totals = {}
    for variant in ("optimized", "ablation"):
        engine = submission.make_engine(ctx, variant)
        trial = replay(engine, requests)
        assert trial.ok, trial.error
        assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)
        steps = engine.counters.steps
        totals[variant] = (sum(s.prefill_chunks for s in steps), sum(s.chunks_skipped for s in steps))
    (run, skipped), (abl_run, abl_skipped) = totals["optimized"], totals["ablation"]
    assert abl_skipped == 0 and skipped > 0
    assert run + skipped == abl_run


def test_prefix_store_is_bounded_and_fresh_per_engine():
    ctx = tiny_context()
    rng = random.Random(4)
    reqs = [{"request_id": f"q{i}", "arrival_ms": 0, "prompt_ids": [rng.randrange(151_000) for _ in range(128)],
             "output_tokens": 1} for i in range(6)]
    engine = Engine(ctx, TwoClock(), prefix_store_mib=0.0)  # retain nothing after completion
    assert replay(engine, reqs).ok
    assert engine.store.retained_bytes() == 0 and len(engine.store) == 0
    first = submission.make_engine(ctx, "optimized")
    assert replay(first, reqs).ok and len(first.store) > 0
    second = submission.make_engine(ctx, "optimized")
    assert second.store is not first.store and len(second.store) == 0


def test_yield_pauses_and_resumes():
    ctx = tiny_context()
    rng = random.Random(6)
    reqs = [{"request_id": f"y{i}", "arrival_ms": 0, "prompt_ids": [rng.randrange(151_000) for _ in range(64)],
             "output_tokens": 5} for i in range(12)]
    engine = Engine(ctx, TwoClock(yield_first=True), prefix_reuse=False)
    trial = replay(engine, reqs)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", reqs)
    assert sum(s.paused for s in engine.counters.steps) >= 4  # the first ones yielded to the 4 waiting
    assert max(s.active for s in engine.counters.steps) <= ctx.max_active


def output_reuse_schedule(seed=8):
    """Repeats of one prompt: arriving with the original (still in prefill), while it decodes (longer), after it
    finished (shorter, longer, one token); and a source with one output token whose repeat must decode the rest."""
    rng = random.Random(seed)
    p = [rng.randrange(151_000) for _ in range(200)]
    q = [rng.randrange(151_000) for _ in range(128)]

    def r(rid, prompt, out):
        return {"request_id": rid, "arrival_ms": 0, "prompt_ids": list(prompt), "output_tokens": out}
    return {0: [r("A", p, 12), r("E", p, 12), r("Q1", q, 1)],
            3: [r("D", p, 30)],  # A is decoding: commit its tokens as they come, then decode from its KV
            10: [r("Q2", q, 5)],  # the source has only its first token: continue from the prompt KV
            30: [r("B", p, 3), r("C", p, 25),  # A finished: shorter (all reused), longer (8 per step, then decode)
                 r("H", p, 11)],  # shorter but over 8: finishes from known tokens at the start of its second step
            31: [r("G", p, 1)]}


@pytest.mark.parametrize("overlap", [False, True])
def test_output_reuse_exact(overlap):
    ctx = tiny_context()
    schedule = output_reuse_schedule()
    requests = [r for step in schedule.values() for r in step]
    engine = Engine(ctx, TwoClock(), prefill_overlap=overlap)
    log = run_steps(engine, schedule, 120)
    got = {}
    for step in log:
        for rid, tok in step:
            got.setdefault(rid, []).append(tok)
    assert got == oracle_for_requests(ctx.target, "cpu", requests)
    per_step = [[rid for rid, _ in step] for step in log]
    assert max(s.count(rid) for s in per_step for rid in s) == 8  # C commits 8 known tokens in one step, not more
    # E: 11 of A's tokens, D: 11 then 18 decoded, B: 2, C: 11, H: 10, G: none beyond its first token, Q2: none known
    assert sum(s.output_reused for s in engine.counters.steps) == 11 + 11 + 2 + 11 + 10
    per_request = {rid: rec["output_reused"] for rid, rec in engine.counters.requests.items()}
    assert per_request == {"A": 0, "E": 11, "Q1": 0, "D": 11, "Q2": 0, "B": 2, "C": 11, "H": 10, "G": 0}
    assert engine.counters.requests["C"]["chunks_skipped"] == 2 and engine.counters.requests["A"]["reused_tokens"] == 0
    assert {rid: len(t) for rid, t in got.items()} == {r["request_id"]: r["output_tokens"] for r in requests}
    assert engine.active == [] and len(engine.kv) == 0


def test_output_reuse_off_alone():
    """The sub-flag turns output reuse off without touching prefix reuse."""
    ctx = tiny_context()
    schedule = output_reuse_schedule()
    requests = [r for step in schedule.values() for r in step]
    engine = Engine(ctx, TwoClock(), output_reuse=False)
    log = run_steps(engine, schedule, 120)
    got = {}
    for step in log:
        for rid, tok in step:
            got.setdefault(rid, []).append(tok)
    assert got == oracle_for_requests(ctx.target, "cpu", requests)
    assert sum(s.output_reused for s in engine.counters.steps) == 0
    assert sum(s.chunks_skipped for s in engine.counters.steps) > 0


def test_variants_differ_in_one_mechanism():
    from engine.config import settings
    opt, abl = settings("optimized"), settings("ablation")
    differing = {k for k in opt if opt[k] != abl[k]}
    assert differing == {"reuse"} and opt["reuse"] and not abl["reuse"]
    assert opt["output_reuse"] and not opt["prefill_overlap"] and opt["budget_ms"] is None and not opt["yield_first"]
    # shared by both variants, as the README and engine/config.py describe
    assert opt["one_token_decode"] and opt["prefill_graphs"] and opt["chunk_wait"] == "decoding"
    assert opt["force_every"] is None


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
@pytest.mark.parametrize("trace", ["reuse", "output_reuse", "one_token"])
def test_submission_variants_exact_on_reuse_traces(variant, trace):
    """The reuse and one-token traces through make_engine, i.e. with the submitted settings (prefill graphs and the
    one-token fast path on); the tests above build Engine directly with its defaults."""
    ctx = tiny_context()
    engine = submission.make_engine(ctx, variant)
    if trace == "output_reuse":
        schedule = output_reuse_schedule()
        requests = [r for step in schedule.values() for r in step]
        got = {}
        for step in run_steps(engine, schedule, 120):
            for rid, tok in step:
                got.setdefault(rid, []).append(tok)
    else:
        requests = reuse_trace() if trace == "reuse" else one_token_trace()
        trial = replay(engine, requests)
        assert trial.ok, trial.error
        got = trial.token_ids
    assert got == oracle_for_requests(ctx.target, "cpu", requests)
    reused = sum(s.reused_tokens + s.output_reused for s in engine.counters.steps)
    assert (reused > 0) == (variant == "optimized")
    assert engine.active == [] and engine.paused == [] and len(engine.kv) == 0


# ---- Phase 5: one-token prompts through the graph decoders ----------------------------------------------------

def one_token_trace(seed=9):
    """16 one-token prompts at once (8 queued), repeats among them, mixed outputs; plus longer prompts around them."""
    rng = random.Random(seed)
    toks = [rng.randrange(151_000) for _ in range(12)]
    reqs = [{"request_id": f"o{i}", "arrival_ms": 0, "prompt_ids": [toks[i % 12]], "output_tokens": rng.choice([1, 2, 9])}
            for i in range(16)]
    reqs += [{"request_id": "l0", "arrival_ms": 0, "prompt_ids": [rng.randrange(151_000) for _ in range(130)],
              "output_tokens": 5},
             {"request_id": "l1", "arrival_ms": 0, "prompt_ids": [toks[0], toks[1]], "output_tokens": 3}]
    return reqs


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("policy", [dict(), dict(yield_first=True), dict(budget_ms=60, force_every=2)])
def test_one_token_prompts_exact(policy, overlap):
    ctx = tiny_context()
    requests = one_token_trace()
    engine = Engine(ctx, TwoClock(one_token_decode=True, **policy), prefill_overlap=overlap)
    trial = replay(engine, requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)
    steps = engine.counters.steps
    assert sum(s.one_token_prefills for s in steps) >= 8  # the rest reuse an identical earlier one-token prompt
    assert max(s.one_token_prefills for s in steps) >= 2  # several in one step, beside the decodes
    assert engine.active == [] and engine.paused == [] and len(engine.kv) == 0


def test_one_token_first_tokens_in_one_step():
    """Eight distinct one-token prompts at once: all first tokens in the first step (one chunk each without it)."""
    ctx = tiny_context()
    reqs = [{"request_id": f"o{i}", "arrival_ms": 0, "prompt_ids": [1000 + i], "output_tokens": 2} for i in range(8)]
    for fast, first_step_tokens in ((True, 8), (False, 1)):
        log = run_steps(Engine(ctx, TwoClock(one_token_decode=fast), prefix_reuse=False), {0: reqs}, 10)
        assert len(log[0]) == first_step_tokens
        got = {}
        for step in log:
            for rid, tok in step:
                got.setdefault(rid, []).append(tok)
        assert got == oracle_for_requests(ctx.target, "cpu", reqs)
