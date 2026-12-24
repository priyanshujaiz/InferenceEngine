"""Run the fixed real-engine suite (harness/suite.py): baseline, ablation and optimized on every trace.

Per trace: N trials, each running every variant in turn (interleaved, so they share the GPU's thermal state; the
order rotates per trial, since on long traces the GPU heats up and the last variant would always run slowest);
per run: warmup, timed replay with a fresh engine, exactness against the oracle (cached on
disk), the judge's primary metric (Burst: p95 TTFT; Pressure: p95 steady worst gap), makespan and Pressure TTFT.
Each non-baseline variant is scored like the judge: ratio B / 2T, points 20 × min(1, ratio), zero if inexact or a
guard fails (makespan ≤ 125 % baseline; Pressure TTFT ≤ 125 % baseline). The summary reports mean points and the
worst-case ratio per family, which is what parameters are chosen by (an inexact trace counts as 0, but a guard failure
keeps its ratio: read it beside the guard-failure count), and flags traces where optimized's median is more than
10 % worse than the ablation's ("worse beyond noise"). Pressure runs record, per steady stream, the steps
behind its worst gap (host times and engine counters). The JSON is rewritten after every trace
("complete": false until the end), so a stopped run keeps the traces it finished. Rerun after every change.

    python -m scripts.run_suite [--variants baseline ablation optimized] [--trials N (default 1)]
        [--only p_syn3 p_repeats] [--inputs public-inputs.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from harness.driver import timed_replay
from harness.metrics import explain_worst_gap, summarize_trial, summarize_variant, ttft_ms
from harness.suite import suite
from scripts.run_practice import engine_factory, load_oracle

VARIANTS = ("baseline", "ablation", "optimized")


def score(base: dict, var: dict, pressure: bool) -> dict:
    out = {"exact": var["min_exact_fraction"] == 1.0 and var["all_ok"], "guard": None}
    key = "median_p95_worst_gap_ms" if pressure else "median_p95_ttft_ms"
    if not out["exact"] or key not in var or key not in base:
        return {**out, "ratio": 0.0, "points": 0.0}
    if var["median_makespan_ms"] > 1.25 * base["median_makespan_ms"]:
        out["guard"] = "makespan"
    elif pressure and var["median_p95_ttft_ms"] > 1.25 * base["median_p95_ttft_ms"]:
        out["guard"] = "pressure_ttft"
    ratio = base[key] / (2 * max(var[key], 0.001))
    return {**out, "ratio": ratio, "points": 0.0 if out["guard"] else 20 * min(1.0, ratio)}


def apply_overrides(pairs: list[str]) -> dict:
    """Apply --set overrides to engine.config and return the resulting settings."""
    from engine import config

    for pair in pairs:
        key, value = pair.split("=", 1)
        variant, field = key.split(".", 1)
        table = {"optimized": config.OPTIMIZED, "ablation": config.ABLATION}[variant]
        if field not in table:
            raise SystemExit(f"unknown setting {field!r}")
        table[field] = None if value.lower() == "none" else (
            value.lower() == "true" if value.lower() in ("true", "false") else type_of(table, field, value))
    print(f"config: optimized={config.OPTIMIZED} ablation={config.ABLATION}", flush=True)
    return {"optimized": dict(config.OPTIMIZED), "ablation": dict(config.ABLATION)}


def type_of(table: dict, field: str, value: str):
    current = table[field]
    if isinstance(current, str):
        return value
    if isinstance(current, bool):
        return value.lower() == "true"
    if isinstance(current, int):
        return int(value)
    return float(value)


def save(results: dict, out: Path) -> None:
    """Write the results so far (atomically: a stopped run never leaves a half-written file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(results))
    tmp.replace(out)


def diagnose(trial, steady: list[str]) -> dict:
    """Per steady stream: where its worst gap happened (steps, host time between steps, engine counters)."""
    return {rid: explain_worst_gap(trial, rid) for rid in steady if len(trial.commit_ms.get(rid, [])) >= 2}


def noise_check(row: dict, key: str) -> dict | None:
    """'Worse beyond noise': optimized's median metric more than 10 % worse than the ablation's."""
    v = row["variants"]
    if "optimized" not in v or "ablation" not in v or key not in v["optimized"] or key not in v["ablation"]:
        return None
    rel = v["optimized"][key] / max(v["ablation"][key], 0.001)
    return {"optimized_over_ablation": rel, "worse_beyond_noise": rel > 1.10}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="run only these trace names")
    ap.add_argument("--inputs", type=Path, help="tokenized public inputs: adds pub_burst and pub_pressure")
    ap.add_argument("--out", type=Path, default=Path("results/runs/suite.json"))
    ap.add_argument("--oracle-cache", type=Path, default=Path(".cache/oracle"))
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only)")
    ap.add_argument("--search", type=int, metavar="N",
                    help="instead of the fixed suite: N search traces per family (harness.suite.search_suite)")
    ap.add_argument("--robustness", action="store_true",
                    help="instead of the fixed suite: scripts/robustness.py's edge, unseen (seeds 7000-7009) and heaviest traces")
    ap.add_argument("--set", nargs="*", default=[], metavar="VARIANT.FIELD=VALUE",
                    help="override engine/config.py, e.g. optimized.budget_ms=140 ablation.yield_first=true")
    args = ap.parse_args()
    overrides = apply_overrides(args.set)

    if args.tiny:
        from harness.tiny import tiny_context
        context, tag, env = tiny_context(), "tiny", {"gpu": "cpu (tiny random model)"}
    else:
        from harness.context import environment, load_context
        context, tag = load_context(), "target"
        env = environment()
    print(json.dumps(env), flush=True)

    public = json.loads(args.inputs.read_text(encoding="utf-8")) if args.inputs else None
    if args.robustness:
        from scripts.robustness import edge_traces, heaviest_traces
        from harness.suite import search_suite
        traces = {**edge_traces(), **search_suite(10, first_seed=7000), **heaviest_traces()}
    elif args.search:
        from harness.suite import search_suite
        traces = search_suite(args.search)
    else:
        traces = suite(public)
    if args.only:
        unknown = set(args.only) - set(traces)
        if unknown:
            raise SystemExit(f"unknown traces: {sorted(unknown)}")
        traces = {k: v for k, v in traces.items() if k in args.only}
    results: dict = {"environment": env, "trials": args.trials, "config": overrides, "complete": False,
                     "traces": {}}
    all_exact = True
    t_start = time.perf_counter()
    for name, (pressure, requests) in traces.items():
        steady = [r["request_id"] for r in requests if r.get("steady")] if pressure else None
        key = "median_p95_worst_gap_ms" if pressure else "median_p95_ttft_ms"
        t0 = time.perf_counter()
        oracle = load_oracle(context, requests, args.oracle_cache, tag)
        row = {"pressure": pressure, "requests": len(requests), "oracle_s": time.perf_counter() - t0, "variants": {}}
        makers = {v: engine_factory(context, v) for v in args.variants}
        summaries: dict = {v: [] for v in args.variants}
        orders = []
        for i in range(args.trials):  # variants interleaved within each trial (same thermal state), and the
            k = i % len(args.variants)  # order rotated per trial, so no variant always runs on the hottest GPU
            orders.append(args.variants[k:] + args.variants[:k])
            for variant in orders[-1]:
                trial = timed_replay(makers[variant], requests, pressure=pressure, device=context.device)
                s = summarize_trial(trial, oracle, steady)
                s["steps"] = trial.steps
                if pressure and trial.ok:
                    s["worst_gap"] = diagnose(trial, steady)
                s["step_ms"] = trial.step_ms
                s["engine_steps"] = trial.engine_steps
                if trial.ok:  # per request: release time, TTFT and the engine's reuse record (report evidence)
                    s["requests"] = {rid: {"arrival_ms": trial.scheduled_arrival_ms[rid], "ttft_ms": ttft,
                                           **((trial.engine_requests or {}).get(rid, {}))}
                                     for rid, ttft in ttft_ms(trial).items()}
                summaries[variant].append(s)
                metric = s.get("p95_worst_gap_ms" if pressure else "p95_ttft_ms")
                print(f"{name:<22} {variant:<9} trial {i + 1}: exact={s['exact_fraction']:.3f}"
                      f" {'gap' if pressure else 'ttft'}={metric if metric is None else round(metric, 1)}"
                      f" makespan={s.get('makespan_ms', float('nan')):,.0f}"
                      f" ttft={s.get('p95_ttft_ms', float('nan')):,.0f}"
                      + ("" if trial.ok else f" ERROR={trial.error}"), flush=True)
        for variant in args.variants:
            agg = summarize_variant(summaries[variant])
            agg["trial_summaries"] = summaries[variant]
            row["variants"][variant] = agg
            all_exact &= agg["all_ok"] and agg["min_exact_fraction"] == 1.0
        if "baseline" in row["variants"]:
            for variant in args.variants:
                if variant != "baseline":
                    row["variants"][variant]["score"] = score(row["variants"]["baseline"], row["variants"][variant],
                                                              pressure)
        row["noise_check"] = noise_check(row, key)
        row["variant_order"] = orders
        results["traces"][name] = row
        save(results, args.out)  # after every trace, so a stopped run keeps the finished traces
        print(f"saved {len(results['traces'])}/{len(traces)} traces to {args.out}", flush=True)

    print(f"\n{'trace':<22} " + " ".join(f"{v:>18}" for v in args.variants if v != "baseline")
          + "   (ratio B/2T of medians, points)")
    fams: dict = {}
    for name, row in results["traces"].items():
        cells = []
        for v in args.variants:
            if v == "baseline" or "score" not in row["variants"][v]:
                continue
            sc = row["variants"][v]["score"]
            fams.setdefault((row["pressure"], v), []).append(sc)
            flag = "" if sc["exact"] else " INEXACT"
            flag += f" GUARD:{sc['guard']}" if sc["guard"] else ""
            cells.append(f"{sc['ratio']:6.2f} {sc['points']:5.1f}{flag:>7}")
        nc = row.get("noise_check")
        if nc and nc["worse_beyond_noise"]:
            cells.append(f"  optimized {nc['optimized_over_ablation']:.2f}x ablation: WORSE BEYOND NOISE")
        if cells:
            print(f"{name:<22} " + " ".join(f"{c:>18}" for c in cells))
    summary = {}
    for (pressure, v), scs in sorted(fams.items()):
        fam = "pressure" if pressure else "burst"
        summary[f"{fam}/{v}"] = {"mean_points": statistics.mean(s["points"] for s in scs),
                                 "worst_ratio": min(s["ratio"] for s in scs),
                                 "inexact": sum(not s["exact"] for s in scs),
                                 "guard_failures": sum(bool(s["guard"]) for s in scs)}
    results["summary"] = summary
    results["complete"] = True
    print()
    for k, s in summary.items():
        print(f"{k:<20} mean points {s['mean_points']:5.2f}  worst ratio {s['worst_ratio']:.2f}"
              f"  inexact {s['inexact']}  guard failures {s['guard_failures']}")
    save(results, args.out)
    print(f"\nwrote {args.out} in {time.perf_counter() - t_start:.0f} s")
    print("SUITE ALL EXACT" if all_exact else "SUITE NOT EXACT")
    return 0 if all_exact else 1


if __name__ == "__main__":
    sys.exit(main())
