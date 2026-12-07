"""Phase 3 engine: baseline scheduling semantics, exactness, KV ownership and isolation between make_engine calls."""

import random

import pytest
import torch

import submission
from engine.baseline import BaselineEngine
from engine.oracle import oracle_for_requests
from engine.runtime import get_runtime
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


@pytest.mark.parametrize("seed", [0, 1])
def test_per_step_emits_identical_to_baseline(seed):
    """Same requests, same tokens, same order, in every step: Phase 3 preserves the baseline's semantics."""
    ctx = tiny_context()
    requests = random_trace(seed)
    schedule = by_step(requests, [0, 0, 0, 1, 3, 7, 20])
    total = 400
    ours = run_steps(submission.make_engine(ctx, "optimized"), schedule, total)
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
    rt = get_runtime(ctx.target, ctx.max_active)  # what make_engine does: reuse + reset
    assert all(not b.any() for d in rt.decoders for b in [d.ids, d.pos, *d.attn_out])

    second = submission.make_engine(ctx, "optimized")
    assert second.runtime is first.runtime  # compiled resources are shared
    assert second.kv is not first.kv and len(second.kv) == 0 and second.queue == [] and second.active == []
    assert second.counters.steps == []
    trial = replay(second, requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)


def test_new_kv_is_zero_filled_and_fixed_capacity():
    ctx = tiny_context()
    engine = submission.make_engine(ctx, "optimized")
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
