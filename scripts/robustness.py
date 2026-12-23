"""Phase 5 robustness: edge traces, unseen random traces, fresh state per make_engine, heaviest traces, memory.

1. Edge traces (below) and `--search N` unseen synthetic traces per family (seeds disjoint from the suite and the
   tuning search): every variant once per trace, order rotated per trace. Per run: exact vs the oracle, contract
   errors, makespan, Pressure TTFT, the guards against the baseline (one trial: a smoke check, not a score), peak
   allocated memory.
2. Fresh state: for each engine variant, with no warmup in between, replay B, A, B, A on fresh engines from one
   factory. A is repeat-heavy (prefix and output reuse inside the replay); B shares 256-token prefixes with A but
   none among its own prompts, so any reuse in B means state leaked from an earlier engine. Checks: every replay
   exact; B reuses nothing; A's reuse the same both times; allocated memory after each replay (engine released) does
   not grow.
3. Heaviest valid traces: 24 × 768 × 64 with every request arriving at 5000 ms (Burst), and 4 steady 768 × 64 plus
   20 delayed 768 × 64 (one at the trigger, 19 at +5000 ms) (Pressure): makespan against the 90 s deadline.

    python -m scripts.robustness [--search 10] [--skip-baseline] [--out results/runs/robustness.json]
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch

from harness.driver import DEADLINE_MS, replay, timed_replay
from harness.metrics import summarize_trial
from harness.suite import search_suite
from harness.workloads import VOCAB, validate_trace
from scripts.run_practice import engine_factory, load_oracle


def _t(rng, n):
    return [rng.randrange(VOCAB) for _ in range(n)]


def _r(i, arrival, prompt, out, steady=False):
    r = {"request_id": f"r{i}", "arrival_ms": arrival, "prompt_ids": prompt, "output_tokens": out}
    if steady:
        r["steady"] = True
    return r


def edge_traces() -> dict[str, tuple[bool, list[dict]]]:
    rng = random.Random("robustness")
    b, p = {}, {}
    b["e_one_len1_out1"] = [_r(0, 0, _t(rng, 1), 1)]
    b["e_one_768_out64"] = [_r(0, 0, _t(rng, 768), 64)]
    b["e_24x1_out64"] = [_r(i, 0, _t(rng, 1), 64) for i in range(24)]
    b["e_24x768_out1"] = [_r(i, 0, _t(rng, 768), 1) for i in range(24)]
    lens = [1, 2, 127, 128, 129, 255, 256, 257, 383, 384, 385, 640, 767, 768]
    b["e_boundaries"] = [_r(i, (i // 3) * 60, _t(rng, n), 1 if i % 2 else 64) for i, n in enumerate(lens)]
    arr = sorted([0, 5000] + [rng.randint(0, 5000) for _ in range(22)])  # gaps: idle engine, empty-arrival steps
    b["e_irregular_5000"] = [_r(i, a, _t(rng, rng.randint(1, 768)), rng.randint(1, 64)) for i, a in enumerate(arr)]
    same = _t(rng, 300)
    b["e_identical_24"] = [_r(i, 0, list(same), rng.randint(1, 64)) for i in range(24)]
    base = _t(rng, 512)
    near = [list(base)]
    for pos in (0, 127, 128, 255, 256, 511):
        q = list(base)
        q[pos] = (q[pos] + 1) % VOCAB
        near.append(q)
    near += [base[:1], base[:128], base[:129], base[:256], base + _t(rng, 256)]
    b["e_near_chain"] = [_r(i, i * 150, q, 16 if i % 3 else 64) for i, q in enumerate(near)]
    sp = [_t(rng, rng.randint(1, 768)) for _ in range(4)]
    p["e_p5_steady12"] = [_r(i, 0, q, 12, True) for i, q in enumerate(sp)] + [_r(4, 0, _t(rng, 200), 30)]
    p["e_p5_steady64_long"] = [_r(i, 0, _t(rng, 768), 64, True) for i in range(4)] + [_r(4, 0, _t(rng, 768), 64)]
    offs = sorted([0] + [rng.randint(0, 5000) for _ in range(19)])
    p["e_p24_steady64"] = ([_r(i, 0, _t(rng, rng.randint(1, 768)), 64, True) for i in range(4)]
                           + [_r(4 + j, o, _t(rng, rng.randint(1, 768)), rng.randint(1, 64)) for j, o in enumerate(offs)])
    p["e_p20x768x64_at_trigger"] = ([_r(i, 0, _t(rng, 768), 64, True) for i in range(4)]
                                    + [_r(4 + j, 0, _t(rng, 768), 64) for j in range(20)])
    sp = [_t(rng, 384) for _ in range(4)]
    p["e_p_repeat_steady"] = ([_r(i, 0, q, 40, True) for i, q in enumerate(sp)]
                              + [_r(4 + j, o, list(sp[j % 4]), out) for j, (o, out) in
                                 enumerate([(0, 64), (0, 1), (20, 12), (100, 40), (300, 64), (2000, 8)])])
    out = {k: (False, v) for k, v in b.items()} | {k: (True, v) for k, v in p.items()}
    for name, (pressure, reqs) in out.items():
        validate_trace(reqs, pressure)
    return out


def heaviest_traces() -> dict[str, tuple[bool, list[dict]]]:
    rng = random.Random("robustness-heaviest")
    out = {"h_burst_24x768x64_at_5000": (False, [_r(i, 5000, _t(rng, 768), 64) for i in range(24)]),
           "h_pressure_24x768x64_late": (True, [_r(i, 0, _t(rng, 768), 64, True) for i in range(4)]
                                         + [_r(4 + j, 0 if j == 0 else 5000, _t(rng, 768), 64) for j in range(20)])}
    for name, (pressure, reqs) in out.items():
        validate_trace(reqs, pressure)
    return out


def fresh_state_traces() -> tuple[list[dict], list[dict]]:
    rng = random.Random("robustness-fresh")
    roots = [_t(rng, 256) for _ in range(4)]
    a = [_r(i, 0, roots[i % 4] + _t(rng, 200), 24) for i in range(4)]  # four originals
    a += [_r(4 + i, 0, list(a[i]["prompt_ids"]), 8 + 8 * i) for i in range(4)]  # exact repeats (output reuse)
    a += [_r(8 + i, 0, roots[i] + _t(rng, 300), 16) for i in range(4)]  # shared 256-token prefixes
    b = [_r(i, 0, roots[i % 4] + _t(rng, 128), 16) for i in range(4)]  # prefixes from A only, distinct roots
    validate_trace(a, False)
    validate_trace(b, False)
    return a, b


def run_traces(context, traces, variants, cache, results_key, results, out_path, k0=0):
    rows = results.setdefault(results_key, {})
    for k, (name, (pressure, reqs)) in enumerate(traces.items()):
        steady = [r["request_id"] for r in reqs if r.get("steady")] if pressure else None
        oracle = load_oracle(context, reqs, cache, "target")
        order = variants[(k + k0) % len(variants):] + variants[:(k + k0) % len(variants)]
        row = {"pressure": pressure, "requests": len(reqs), "order": order, "variants": {}}
        for v in order:
            try:
                trial = timed_replay(engine_factory(context, v), reqs, pressure=pressure, device=context.device)
                s = summarize_trial(trial, oracle, steady)
                s.pop("requests", None)
            except Exception as exc:  # noqa: BLE001 - a crash is a robustness finding, record it and go on
                s = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "exact_fraction": 0.0}
                torch.cuda.empty_cache()
            row["variants"][v] = {key: s.get(key) for key in ("ok", "error", "exact_fraction", "makespan_ms",
                                                              "p95_ttft_ms", "p95_worst_gap_ms", "peak_allocated_mib")}
        base = row["variants"].get("baseline")
        for v, s in row["variants"].items():
            flags = []
            if not s["ok"] or s["exact_fraction"] != 1.0:
                flags.append("INEXACT/ERROR" if s["ok"] else f"ERROR {s['error']}")
            if v != "baseline" and base and base["ok"] and s["ok"]:
                if s["makespan_ms"] > 1.25 * base["makespan_ms"]:
                    flags.append("makespan guard")
                if pressure and s["p95_ttft_ms"] > 1.25 * base["p95_ttft_ms"]:
                    flags.append("pressure TTFT guard")
            if s["ok"] and s["makespan_ms"] > 0.5 * DEADLINE_MS:
                flags.append("makespan > 45 s")
            s["flags"] = flags
            metric = s.get("p95_worst_gap_ms") if pressure else s.get("p95_ttft_ms")
            print(f"{name:<28} {v:<9} exact={s['exact_fraction']:.3f} "
                  f"{'gap' if pressure else 'ttft'}={'-' if metric is None else f'{metric:.1f}'} "
                  f"makespan={s.get('makespan_ms') or 0:,.0f} peak={s.get('peak_allocated_mib') or 0:,.0f} MiB"
                  + (f"  [{'; '.join(flags)}]" if flags else ""), flush=True)
        rows[name] = row
        out_path.write_text(json.dumps(results, indent=1))


def reuse_totals(engine) -> dict:
    recs = getattr(getattr(engine, "counters", None), "requests", {}) or {}
    return {f: sum(r.get(f, 0) for r in recs.values()) for f in ("reused_tokens", "output_reused", "chunks_skipped")}


def fresh_state(context, variants, cache) -> dict:
    a, b = fresh_state_traces()
    oracles = {"A": load_oracle(context, a, cache, "target"), "B": load_oracle(context, b, cache, "target")}
    res = {}
    for v in variants:
        if v == "baseline":
            continue
        make = engine_factory(context, v)
        runs = []
        for label, reqs in (("B", b), ("A", a), ("B", b), ("A", a)):
            engine = make()
            trial = replay(engine, reqs)
            exact = trial.ok and all(trial.token_ids[r] == oracles[label][r] for r in oracles[label])
            totals = reuse_totals(engine)
            del engine
            gc.collect()
            torch.cuda.synchronize()
            runs.append({"trace": label, "ok": trial.ok, "error": trial.error, "exact": exact, **totals,
                         "allocated_after_mib": torch.cuda.memory_allocated() / 2**20})
            print(f"fresh {v:<9} {label}: exact={exact} reuse={totals} "
                  f"allocated after={runs[-1]['allocated_after_mib']:.0f} MiB", flush=True)
        a_runs = [r for r in runs if r["trace"] == "A"]
        b_runs = [r for r in runs if r["trace"] == "B"]
        keys = ("reused_tokens", "output_reused", "chunks_skipped")
        # memory_flat starts at runs[1]: the first engine of the process also builds the per-process runtime (graphs,
        # streams) and the first CUDA/cuBLAS allocations, which stay allocated by design
        checks = {"all_exact": all(r["exact"] for r in runs),
                  "b_reuses_nothing": all(r["reused_tokens"] == 0 and r["output_reused"] == 0 for r in b_runs),
                  "a_reuse_same": all(a_runs[0][k] == a_runs[1][k] for k in keys),
                  "memory_flat": max(r["allocated_after_mib"] for r in runs[1:]) - runs[1]["allocated_after_mib"] < 1}
        res[v] = {"runs": runs, "checks": checks}
        print(f"fresh {v}: {checks}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", type=int, default=10, help="unseen synthetic traces per family")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--parts", nargs="*", default=["fresh", "edge", "search", "heaviest"])
    ap.add_argument("--out", type=Path, default=Path("results/runs/robustness.json"))
    ap.add_argument("--oracle-cache", type=Path, default=Path(".cache/oracle"))
    args = ap.parse_args()

    from harness.context import environment, load_context
    context = load_context()
    variants = ["optimized", "ablation"] + ([] if args.skip_baseline else ["baseline"])
    props = torch.cuda.get_device_properties(context.device)
    results: dict = {"environment": environment(), "variants": variants,
                     "gpu_total_mib": props.total_memory / 2**20}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if "fresh" in args.parts:
        results["fresh_state"] = fresh_state(context, variants, args.oracle_cache)
        args.out.write_text(json.dumps(results, indent=1))
    if "edge" in args.parts:
        run_traces(context, edge_traces(), variants, args.oracle_cache, "edge", results, args.out)
    if "search" in args.parts:
        run_traces(context, search_suite(args.search, first_seed=7000), variants, args.oracle_cache, "search",
                   results, args.out, k0=1)
    if "heaviest" in args.parts:
        run_traces(context, heaviest_traces(), variants, args.oracle_cache, "heaviest", results, args.out, k0=2)
    results["seconds"] = time.perf_counter() - t0

    runs = [(part, name, v, s) for part in ("edge", "search", "heaviest") for name, row in results.get(part, {}).items()
            for v, s in row["variants"].items()]
    inexact = [(n, v) for _, n, v, s in runs if not s["ok"] or s["exact_fraction"] != 1.0]
    guards = [(n, v, f) for _, n, v, s in runs for f in s["flags"] if "guard" in f]
    peak = max((s.get("peak_allocated_mib") or 0 for *_, s in runs), default=0)
    longest = max(((s.get("makespan_ms") or 0, n, v) for _, n, v, s in runs if v != "baseline"), default=(0, "", ""))
    fresh_ok = all(all(r["checks"].values()) for r in results.get("fresh_state", {}).values())
    results["summary"] = {"runs": len(runs), "inexact_or_error": inexact, "guard_flags": guards,
                          "peak_allocated_mib": peak, "longest_makespan": longest, "fresh_state_ok": fresh_ok}
    args.out.write_text(json.dumps(results, indent=1))
    print(f"\n{len(runs)} runs in {results['seconds'] / 60:.1f} min; inexact/error: {inexact or 'none'}; "
          f"guard flags: {guards or 'none'}")
    print(f"peak allocated {peak:,.0f} MiB of {results['gpu_total_mib']:,.0f}; longest engine makespan "
          f"{longest[0] / 1000:.1f} s ({longest[1]}, {longest[2]}) vs {DEADLINE_MS / 1000:.0f} s deadline; "
          f"fresh state {'OK' if fresh_ok else 'FAILED'}")
    ok = not inexact and fresh_ok
    print("ROBUSTNESS DONE: " + ("ALL EXACT" if ok else "PROBLEMS FOUND"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
