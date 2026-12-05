"""Baseline engine: step order per the brief, and exact match with the oracle on varied traces (tiny model)."""

import random

from engine.baseline import BaselineEngine
from engine.oracle import oracle_for_requests
from harness.driver import replay
from harness.tiny import tiny_context


def test_step_order_matches_brief():
    """Decodes first in admission order, then one prefill chunk for the oldest prefilling request."""
    ctx = tiny_context()
    engine = BaselineEngine(ctx)
    reqs = [{"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": [5] * n, "output_tokens": 3}
            for i, n in enumerate([1, 200, 1])]

    def step(arrivals):
        emitted = []
        engine.step(arrivals, lambda rid, tok: emitted.append(rid))
        return emitted

    assert step(reqs) == ["r0"]  # r0's only chunk finishes its prompt -> first token
    assert step([]) == ["r0"]  # r0 decodes; r1's first chunk (128 of 200) emits nothing
    assert step([]) == ["r0", "r1"]  # r0 decodes (3rd token, done); r1's final chunk -> first token
    assert step([]) == ["r1", "r2"]  # r1 decodes; r2 (oldest still prefilling) finishes its prompt
    assert [r.request_id for r in engine.active] == ["r1", "r2"]
    assert step([]) == ["r1", "r2"]  # r1 done; r2 decodes
    assert step([]) == ["r2"] and engine.active == []


def test_admission_cap_and_fifo():
    ctx = tiny_context()
    engine = BaselineEngine(ctx)
    reqs = [{"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": [3, 4], "output_tokens": 2} for i in range(11)]
    engine.step(reqs, lambda *_: None)
    assert len(engine.active) == 8 and [r["request_id"] for r in engine.queue] == ["r8", "r9", "r10"]


def random_trace(seed, n=14):
    rng = random.Random(seed)
    lengths = [1, 2, 127, 128, 129, 255, 300, 768] + [rng.randint(1, 768) for _ in range(n - 8)]
    rng.shuffle(lengths)
    return [{"request_id": f"q{i}", "arrival_ms": rng.choice([0, 0, 3, 7, 20]),
             "prompt_ids": [rng.randrange(151_000) for _ in range(length)],
             "output_tokens": rng.choice([1, 2, 5, 17, 64])}
            for i, length in enumerate(lengths)]


def test_baseline_matches_oracle_on_random_trace():
    ctx = tiny_context()
    requests = random_trace(0)  # 14 requests (> 8 active), lengths 1..768 incl. chunk edges, outputs 1..64
    oracle = oracle_for_requests(ctx.target, "cpu", requests)
    trial = replay(BaselineEngine(ctx), requests)
    assert trial.ok, trial.error
    assert trial.token_ids == oracle


def test_baseline_pressure_shape_matches_oracle():
    ctx = tiny_context()
    rng = random.Random(1)
    steady = [{"request_id": f"s{i}", "arrival_ms": 0, "prompt_ids": [rng.randrange(1000) for _ in range(128)],
               "output_tokens": 12, "steady": True} for i in range(4)]
    longs = [{"request_id": f"p{i}", "arrival_ms": off, "prompt_ids": [rng.randrange(1000) for _ in range(768)],
              "output_tokens": 4} for i, off in enumerate([0, 0, 15.5])]
    requests = steady + longs
    trial = replay(BaselineEngine(ctx), requests, pressure=True)
    assert trial.ok, trial.error
    assert trial.trigger_ms is not None
    assert all(trial.scheduled_arrival_ms[p["request_id"]] >= trial.trigger_ms for p in longs)
    assert trial.token_ids == oracle_for_requests(ctx.target, "cpu", requests)
