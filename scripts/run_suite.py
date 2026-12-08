"""Run the fixed real-engine suite (harness/suite.py): baseline, ablation and optimized on every trace.

Per trace and variant: warmup, timed replay with a fresh engine (N trials), exactness against the oracle (cached on
disk), the judge's primary metric (Burst: p95 TTFT; Pressure: p95 steady worst gap), makespan and Pressure TTFT.
Each non-baseline variant is scored like the judge: ratio B / 2T, points 20 × min(1, ratio), zero if inexact or a
guard fails (makespan ≤ 125 % baseline; Pressure TTFT ≤ 125 % baseline). The summary reports mean points and the
worst-case ratio per family, which is what parameters are chosen by. Rerun after every change.

    python -m scripts.run_suite [--variants baseline ablation optimized] [--trials 1] [--only b_len1 p_repeats]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from harness.driver import timed_replay
from harness.metrics import summarize_trial, summarize_variant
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
    if isinstance(current, bool):
        return value.lower() == "true"
    if isinstance(current, int):
        return int(value)
    return float(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="run only these trace names")
    ap.add_argument("--out", type=Path, default=Path("results/runs/suite.json"))
    ap.add_argument("--oracle-cache", type=Path, default=Path(".cache/oracle"))
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only)")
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

    traces = suite()
    if args.only:
        traces = {k: v for k, v in traces.items() if k in args.only}
    results: dict = {"environment": env, "trials": args.trials, "config": overrides, "traces": {}}
    all_exact = True
    t_start = time.perf_counter()
    for name, (pressure, requests) in traces.items():
        steady = [r["request_id"] for r in requests if r.get("steady")] if pressure else None
        t0 = time.perf_counter()
        oracle = load_oracle(context, requests, args.oracle_cache, tag)
        row = {"pressure": pressure, "requests": len(requests), "oracle_s": time.perf_counter() - t0, "variants": {}}
        for variant in args.variants:
            make = engine_factory(context, variant)
            summaries = []
            for _ in range(args.trials):
                trial = timed_replay(make, requests, pressure=pressure, device=context.device)
                s = summarize_trial(trial, oracle, steady)
                s["steps"] = trial.steps
                summaries.append(s)
            agg = summarize_variant(summaries)
            agg["trial_summaries"] = summaries
            row["variants"][variant] = agg
            exact = agg["all_ok"] and agg["min_exact_fraction"] == 1.0
            all_exact &= exact
            metric = agg.get("median_p95_worst_gap_ms" if pressure else "median_p95_ttft_ms")
            print(f"{name:<22} {variant:<9} exact={agg['min_exact_fraction']:.3f}"
                  f" {'gap' if pressure else 'ttft'}={metric if metric is None else round(metric, 1)}"
                  f" makespan={agg.get('median_makespan_ms', float('nan')):,.0f}"
                  f" ttft={agg.get('median_p95_ttft_ms', float('nan')):,.0f}"
                  + ("" if agg["all_ok"] else f" ERROR={summaries[0]['error']}"), flush=True)
        if "baseline" in row["variants"]:
            for variant in args.variants:
                if variant != "baseline":
                    row["variants"][variant]["score"] = score(row["variants"]["baseline"], row["variants"][variant],
                                                              pressure)
        results["traces"][name] = row

    print(f"\n{'trace':<22} " + " ".join(f"{v:>18}" for v in args.variants if v != "baseline") + "   (ratio B/2T, points)")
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
    print()
    for k, s in summary.items():
        print(f"{k:<20} mean points {s['mean_points']:5.2f}  worst ratio {s['worst_ratio']:.2f}"
              f"  inexact {s['inexact']}  guard failures {s['guard_failures']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {args.out} in {time.perf_counter() - t_start:.0f} s")
    print("SUITE ALL EXACT" if all_exact else "SUITE NOT EXACT")
    return 0 if all_exact else 1


if __name__ == "__main__":
    sys.exit(main())
