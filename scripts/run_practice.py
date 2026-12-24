"""Run the public practice experiment and write results/practice.json.

For each workload: N trials, each running every variant in turn (interleaved, order rotated per trial); per run: warm
up, replay with a fresh engine, check every token against the oracle; then print a summary and record the raw trials.

Usage (from the repo root, on a T4 with the pinned environment; tokenizes the public workloads to public-inputs.json
first if that file is missing; a full run replaces results/practice.json):
    python -m scripts.run_practice
CPU dry run with the tiny random model (logic check only, not a valid result):
    python -m scripts.run_practice --inputs public-inputs.json --tiny --out /tmp/practice-tiny.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from harness.driver import timed_replay
from harness.metrics import summarize_trial, summarize_variant
from harness.record import VARIANTS, WORKLOADS, update_results, validate


def engine_factory(context, variant: str):
    if variant == "baseline":
        from engine.baseline import BaselineEngine

        return lambda: BaselineEngine(context)
    from submission import make_engine

    return lambda: make_engine(context, variant)


def load_oracle(context, requests: list[dict], cache_dir: Path, tag: str) -> dict[str, list[int]]:
    """Oracle outputs, cached on disk per model and exact request content."""
    from engine.oracle import oracle_for_requests

    key = hashlib.sha256(
        json.dumps([[r["request_id"], r["prompt_ids"], r["output_tokens"]] for r in requests]).encode()
    ).hexdigest()[:16]
    path = cache_dir / f"oracle-{tag}-{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    oracle = oracle_for_requests(context.target, context.device, requests)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(oracle) + "\n", encoding="utf-8")
    return oracle


def fmt(x, unit="") -> str:
    return "—" if x is None else f"{x:,.1f}{unit}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"),
                        help="tokenized public workloads; created from public-workloads.json if missing")
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS), choices=WORKLOADS)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tiny", action="store_true", help="CPU dry run with the tiny random model")
    parser.add_argument("--oracle-cache", type=Path, default=Path(".cache/oracle"))
    args = parser.parse_args()
    if args.tiny and args.out == Path(parser.get_default("out")):
        parser.error("--tiny needs an explicit --out (it must not replace the official results/practice.json)")

    if args.tiny:
        from harness.context import TARGET_REVISION
        from harness.tiny import tiny_context

        context, tag = tiny_context(), "tiny"
        import torch
        import transformers

        environment = {"gpu": "cpu (tiny random model)", "torch": torch.__version__,
                       "transformers": transformers.__version__, "target_revision": TARGET_REVISION}
    else:
        from harness.context import environment as get_environment
        from harness.context import load_context

        context, tag = load_context(), "target"
        environment = get_environment()
    print(json.dumps(environment))

    if not args.inputs.exists():  # tokenize the public workloads with the organizer's converter (pinned tokenizer)
        from transformers import AutoTokenizer

        from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare

        tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        prepared = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
        args.inputs.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
        print(f"tokenized {PUBLIC_DATA.name} -> {args.inputs}")
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    full_run = set(args.workloads) == set(WORKLOADS) and set(args.variants) == set(VARIANTS)
    if full_run and args.out.exists():
        args.out.unlink()  # a full run replaces the file (no trials from an earlier run or environment are kept)
        print(f"replacing {args.out}")
    all_exact = True
    rows = []
    for workload in args.workloads:
        requests = inputs[workload]
        pressure = workload == "pressure"
        steady = [r["request_id"] for r in requests if r.get("steady")] if pressure else None
        oracle = load_oracle(context, requests, args.oracle_cache, tag)
        makers = {v: engine_factory(context, v) for v in args.variants}
        trials: dict = {v: [] for v in args.variants}
        summaries: dict = {v: [] for v in args.variants}
        for i in range(args.trials):
            # Variants interleaved within each trial, so they share the GPU's thermal state, with the order rotated
            # per trial, so no variant always runs on the hottest GPU (the T4 heats up and throttles on long traces).
            k = i % len(args.variants)
            for variant in args.variants[k:] + args.variants[:k]:
                trial = timed_replay(makers[variant], requests, pressure=pressure, device=context.device)
                s = summarize_trial(trial, oracle, steady)
                trials[variant].append(trial)
                summaries[variant].append(s)
                print(f"{workload:8s} {variant:9s} trial {i + 1}: exact={s['exact_fraction']:.3f} "
                      f"makespan={fmt(s.get('makespan_ms'), ' ms')} p95_ttft={fmt(s.get('p95_ttft_ms'), ' ms')} "
                      f"p95_worst_gap={fmt(s.get('p95_worst_gap_ms'), ' ms')} "
                      f"peak={fmt(s.get('peak_allocated_mib'), ' MiB')} steps={trial.steps}"
                      + (f" ERROR={trial.error}" if trial.error else ""), flush=True)
        for variant in args.variants:
            agg = summarize_variant(summaries[variant])
            all_exact &= agg["all_ok"] and agg["min_exact_fraction"] == 1.0
            rows.append((workload, variant, agg))
            update_results(args.out, environment, workload, variant, trials[variant])

    print("\nworkload  variant    exact(min)  makespan   p95 TTFT   p95 worst gap   peak MiB   (medians of trials)")
    for workload, variant, a in rows:
        print(f"{workload:9s} {variant:10s} {a['min_exact_fraction']:10.3f}  {fmt(a.get('median_makespan_ms')):>9s}  "
              f"{fmt(a.get('median_p95_ttft_ms')):>9s}  {fmt(a.get('median_p95_worst_gap_ms')):>13s}  "
              f"{fmt(a.get('max_peak_allocated_mib')):>9s}")

    # a full run on the target must hold the brief's complete format (every workload and variant, 3 trials each);
    # a tiny CPU dry run is a logic check only (no GPU memory), so its format problems are printed but do not fail it
    strict = full_run and not args.tiny
    problems = validate(json.loads(args.out.read_text(encoding="utf-8")), complete=strict,
                        trials=3 if strict else args.trials)
    print(f"\nwrote {args.out}" + ("" if not problems else f" with {len(problems)} format problems:"))
    for p in problems[:20]:
        print("  -", p)
    print("ALL EXACT" if all_exact else "NOT EXACT: see trials above")
    return 0 if all_exact and (args.tiny or not problems) else 1


if __name__ == "__main__":
    sys.exit(main())
