"""Fixed real-engine evaluation suite: 13 Burst + 10 Pressure traces (+ the public pair) inside the official envelope.

Hand-specified hard cases plus seeded synthetic traces (harness/workloads.py). Deterministic: the same suite every
run, so results are comparable across changes. Used for exactness checks, tuning (by worst-case ratio) and
regression after every change; never for decisions about specific request IDs or shapes inside the engine.
"""

from __future__ import annotations

import random

from harness.workloads import (VOCAB, burst_trace, burst_trace_light, pressure_trace, pressure_trace_light,
                               validate_trace)


def _tokens(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(VOCAB) for _ in range(n)]


def _req(i: int, arrival: int, prompt: list[int], out: int, steady: bool = False) -> dict:
    r = {"request_id": f"r{i}", "arrival_ms": arrival, "prompt_ids": prompt, "output_tokens": out}
    if steady:
        r["steady"] = True
    return r


def _burst_cases() -> dict[str, list[dict]]:
    rng = random.Random("suite-burst")
    cases = {}
    # 24 simultaneous mixed requests (16 queued beyond the 8 active)
    cases["b_24_simultaneous"] = [_req(i, 0, _tokens(rng, rng.randint(1, 768)), rng.randint(1, 64)) for i in range(24)]
    # eight simultaneous 768-token prompts with 64 outputs
    cases["b_8x768"] = [_req(i, 0, _tokens(rng, 768), 64) for i in range(8)]
    # length-1 prompts and length-1 outputs, more than 8 at once
    cases["b_len1"] = [_req(i, 0, _tokens(rng, 1), 1) for i in range(16)]
    # late arrivals: a busy start, then requests at 3–5 s
    early = [_req(i, 0, _tokens(rng, rng.choice([256, 512, 768])), 48) for i in range(8)]
    late = [_req(8 + i, a, _tokens(rng, rng.randint(1, 768)), rng.randint(1, 64))
            for i, a in enumerate(sorted(rng.randint(3000, 5000) for _ in range(6)))]
    cases["b_late"] = early + late
    # repeats after the original has completed, shared prefixes and near matches
    base = [_tokens(rng, n) for n in (512, 300, 768, 128)]
    reqs = [_req(i, 0, p, 8) for i, p in enumerate(base)]
    reqs += [_req(4, 2500, list(base[0]), 24), _req(5, 2600, base[2][:384] + _tokens(rng, 100), 24),
             _req(6, 2700, base[1][:299] + [base[1][299] ^ 1], 24), _req(7, 2800, base[3][:128], 24),
             _req(8, 2900, list(base[2]), 1)]
    cases["b_repeat_after_done"] = reqs
    # repeats while the original is still in prefill or decoding: equal, shorter and longer outputs, among other load
    orig = _tokens(rng, 512)
    reqs = [_req(0, 0, orig, 32), _req(1, 0, list(orig), 32)]
    reqs += [_req(2 + i, 0, _tokens(rng, rng.randint(64, 768)), 24) for i in range(4)]
    reqs += [_req(6, 150, list(orig), 64), _req(7, 150, list(orig), 4), _req(8, 400, list(orig), 40)]
    cases["b_repeats_live"] = reqs
    # a single request with a short, non-aligned prompt: TTFT is one small prefill forward
    cases["b_single"] = [_req(0, 0, _tokens(rng, 45), 16)]
    # maximum load: 24 simultaneous 768-token prompts × 64 outputs (90 s deadline, makespan guard, peak memory)
    cases["b_max_load"] = [_req(i, 0, _tokens(rng, 768), 64) for i in range(24)]
    for s in range(5):
        cases[f"b_syn{s}"] = burst_trace(1000 + s)
    return cases


def _pressure_cases() -> dict[str, list[dict]]:
    rng = random.Random("suite-pressure")
    cases = {}
    # long steady prompts: steady streams are still prefilling when the trigger fires
    steady = [_req(i, 0, _tokens(rng, 768), 48, steady=True) for i in range(4)]
    cases["p_long_steady"] = steady + [_req(4 + j, off, _tokens(rng, 768), 16)
                                       for j, off in enumerate([0, 0, 40, 40, 100, 100, 160, 160])]
    # 20 simultaneous 768-token prompts at the trigger
    steady = [_req(i, 0, _tokens(rng, 128), 64, steady=True) for i in range(4)]
    cases["p_20x768_at_trigger"] = steady + [_req(4 + j, 0, _tokens(rng, 768), 16) for j in range(20)]
    # mixed steady prompt lengths incl. 1 and 768, late arrivals up to 5 s
    steady = [_req(i, 0, _tokens(rng, n), 40, steady=True) for i, n in enumerate([1, 300, 768, 129])]
    cases["p_mixed_steady_late"] = steady + [_req(4 + j, off, _tokens(rng, rng.randint(1, 768)), rng.randint(1, 64))
                                             for j, off in enumerate([0, 0, 0, 500, 1500, 3000, 4500, 5000])]
    # minimal: one delayed request; length-1 prompts and short outputs
    steady = [_req(i, 0, _tokens(rng, 1), 12, steady=True) for i in range(4)]
    cases["p_minimal_len1"] = steady + [_req(4, 0, _tokens(rng, 1), 1)]
    # delayed requests repeating steady prompts (prefix reuse from live streams) plus duplicates of each other
    sp = [_tokens(rng, 256) for _ in range(4)]
    steady = [_req(i, 0, p, 64, steady=True) for i, p in enumerate(sp)]
    dup = _tokens(rng, 640)
    cases["p_repeats"] = steady + [_req(4 + j, off, p, 16) for j, (off, p) in enumerate(
        [(0, sp[0] + _tokens(rng, 300)), (0, list(dup)), (40, list(dup)), (100, sp[2][:128] + _tokens(rng, 500)),
         (160, list(dup)), (160, list(sp[1]))])]
    for s in range(5):
        cases[f"p_syn{s}"] = pressure_trace(1000 + s)
    return cases


def search_suite(n: int, first_seed: int = 2000) -> dict[str, tuple[bool, list[dict]]]:
    """Wider search for weak shapes: per family n synthetic traces, half across the whole envelope and half light
    (few requests, sparse arrivals on an idle engine, short prompts, steady streams still prefilling at the
    trigger). Seeds are disjoint from the fixed suite's."""
    out = {}
    for s in range(first_seed, first_seed + n):
        light = s % 2 == 1
        out[f"sb{'l' if light else ''}{s}"] = (False, burst_trace_light(s) if light else burst_trace(s))
    for s in range(first_seed, first_seed + n):
        light = s % 2 == 1
        out[f"sp{'l' if light else ''}{s}"] = (True, pressure_trace_light(s) if light else pressure_trace(s))
    for name, (pressure, reqs) in out.items():
        validate_trace(reqs, pressure)
    return out


def suite(public_inputs: dict | None = None) -> dict[str, tuple[bool, list[dict]]]:
    """name -> (pressure, requests), in a fixed order. With the tokenized public inputs, the public pair is
    included first (pub_burst, pub_pressure) so the scorecard shows them beside the hard cases."""
    out = {}
    if public_inputs is not None:
        out["pub_burst"] = (False, public_inputs["burst"])
        out["pub_pressure"] = (True, public_inputs["pressure"])
    out.update({name: (False, reqs) for name, reqs in _burst_cases().items()})
    out.update({name: (True, reqs) for name, reqs in _pressure_cases().items()})
    for name, (pressure, reqs) in out.items():
        validate_trace(reqs, pressure)
    return out
