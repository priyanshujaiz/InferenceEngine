"""Synthetic Burst and Pressure traces covering the official evaluation envelope.

Used for tuning and stress tests, so decisions are not fitted to the two public traces. Bounds (problem statement):
Burst 1–24 requests; Pressure 4 steady streams at time zero (12–64 outputs) plus 1–20 delayed requests, at least one
at offset zero; prompts 1–768 valid token IDs; outputs 1–64; integer offsets 0–5,000 ms; simultaneous and irregular
arrivals; repeated prompts, shared prefixes, near matches and non-aligned lengths.

Request IDs are uninformative (`r0`, `r1`, … in fixture order), like a fixture the engine cannot read meaning from.
"""

from __future__ import annotations

import random

VOCAB = 151_643  # valid ordinary token IDs: 0 .. eos_id - 1
MAX_PROMPT, MAX_OUTPUT, MAX_OFFSET = 768, 64, 5000


def _length(rng: random.Random) -> int:
    kind = rng.random()
    if kind < 0.15:
        return rng.randint(1, 16)
    if kind < 0.3:
        return rng.choice([127, 128, 129, 255, 256, 257, 384, 512, 640, 767, 768])
    return rng.randint(1, MAX_PROMPT)


def _prompt(rng: random.Random, earlier: list[list[int]]) -> list[int]:
    """Fresh content, or related to an earlier prompt: exact repeat, shared prefix + new tail, near match."""
    if earlier and rng.random() < 0.45:
        src = rng.choice(earlier)
        kind = rng.random()
        if kind < 0.35:
            return list(src)  # exact repeat
        if kind < 0.8:
            cut = rng.choice([128, 256, 384, rng.randint(1, len(src))])
            cut = min(cut, len(src))
            tail = [rng.randrange(VOCAB) for _ in range(rng.randint(0, MAX_PROMPT - cut))]
            return (src[:cut] + tail)[:MAX_PROMPT] or [rng.randrange(VOCAB)]
        near = list(src)  # near match: one token changed
        near[rng.randrange(len(near))] = rng.randrange(VOCAB)
        return near
    return [rng.randrange(VOCAB) for _ in range(_length(rng))]


def _arrivals(rng: random.Random, n: int) -> list[int]:
    pattern = rng.choice(["simultaneous", "waves", "irregular", "late"])
    if pattern == "simultaneous":
        return [0] * n
    if pattern == "waves":
        step = rng.choice([40, 80, 200, 500])
        size = rng.randint(1, 6)
        return [min(MAX_OFFSET, (i // size) * step) for i in range(n)]
    if pattern == "irregular":
        return sorted(rng.randint(0, MAX_OFFSET) for _ in range(n))
    return sorted([0] * (n // 2) + [rng.randint(1000, MAX_OFFSET) for _ in range(n - n // 2)])  # late arrivals


def burst_trace(seed: int, n: int | None = None) -> list[dict]:
    rng = random.Random(f"burst-{seed}")
    n = n or rng.randint(1, 24)
    prompts: list[list[int]] = []
    for _ in range(n):
        prompts.append(_prompt(rng, prompts))
    arrivals = _arrivals(rng, n)
    out = rng.choice([None, 24, 64])  # fixed or mixed output budgets
    return [{"request_id": f"r{i}", "arrival_ms": a, "prompt_ids": p,
             "output_tokens": out or rng.randint(1, MAX_OUTPUT)} for i, (p, a) in enumerate(zip(prompts, arrivals))]


def pressure_trace(seed: int, n_delayed: int | None = None) -> list[dict]:
    rng = random.Random(f"pressure-{seed}")
    n_delayed = n_delayed or rng.randint(1, 20)
    prompts: list[list[int]] = []
    steady_len = rng.choice([None, 128])
    reqs = []
    for i in range(4):
        p = [rng.randrange(VOCAB) for _ in range(steady_len or _length(rng))]
        prompts.append(p)
        reqs.append({"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": p,
                     "output_tokens": rng.randint(12, MAX_OUTPUT), "steady": True})
    offsets = _arrivals(rng, n_delayed)
    offsets[0] = 0  # at least one delayed request at offset zero
    long_bias = rng.random() < 0.5
    for j, off in enumerate(sorted(offsets)):
        if long_bias and rng.random() < 0.7:
            p = [rng.randrange(VOCAB) for _ in range(rng.randint(512, MAX_PROMPT))]
        else:
            p = _prompt(rng, prompts)
        prompts.append(p)
        reqs.append({"request_id": f"r{4 + j}", "arrival_ms": off, "prompt_ids": p,
                     "output_tokens": rng.randint(1, MAX_OUTPUT)})
    return reqs


def validate_trace(reqs: list[dict], pressure: bool) -> None:
    """Assert a trace is inside the official envelope."""
    assert 1 <= len(reqs) <= 24 and len({r["request_id"] for r in reqs}) == len(reqs)
    for r in reqs:
        assert 1 <= len(r["prompt_ids"]) <= MAX_PROMPT and all(0 <= t < VOCAB for t in r["prompt_ids"])
        assert 1 <= r["output_tokens"] <= MAX_OUTPUT and 0 <= r["arrival_ms"] <= MAX_OFFSET
        assert isinstance(r["arrival_ms"], int)
    if pressure:
        steady = [r for r in reqs if r.get("steady")]
        assert len(steady) == 4 and len(reqs) >= 5
        assert all(r["arrival_ms"] == 0 and 12 <= r["output_tokens"] <= 64 for r in steady)
        assert any(r["arrival_ms"] == 0 for r in reqs if not r.get("steady"))
