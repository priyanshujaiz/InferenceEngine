"""Report table and figures from results/practice.json (the official practice run).

Writes to results/figures/:
  practice-table.md        per workload and variant: exact fraction against the baseline's tokens (min; run_practice
                           checks the baseline against the oracle), makespan, p95 TTFT, p95 worst gap, peak MiB
                           (medians of the 3 trials, judge definitions), and the ratio B / 2T against the baseline
  burst-ttft.png           Burst: TTFT per request in release order, median of 3 trials, min–max whiskers
  pressure-timelines.png   Pressure: steady streams' tokens over time per variant (the trial with the median worst gap),
                           trigger and delayed requests' first tokens marked
  pressure-gaps.png        Pressure: distribution (CDF) of every steady inter-token gap, all trials, per variant

Needs matplotlib (report material only; not an engine dependency):
    pip install matplotlib && python -m scripts.report_figures [--practice results/practice.json] [--inputs public-inputs.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.driver import Trial  # noqa: E402
from harness.metrics import makespan_ms, nearest_rank_p95, ttft_ms, worst_gap_ms  # noqa: E402

VARIANTS = ("baseline", "ablation", "optimized")
# validated categorical slots 1-3 (dataviz reference palette, light): fixed per variant in every figure
COLOR = {"optimized": "#2a78d6", "ablation": "#eb6834", "baseline": "#1baf7a"}
LABEL = {"baseline": "baseline", "ablation": "ablation (reuse off)", "optimized": "optimized"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def trials(doc, workload, variant) -> list[Trial]:
    return [Trial(token_ids=t["token_ids"], scheduled_arrival_ms=t["scheduled_arrival_ms"], commit_ms=t["commit_ms"],
                  peak_allocated_mib=t.get("peak_allocated_mib")) for t in doc["workloads"][workload][variant]["trials"]]


def p95_gap(trial, steady):
    return nearest_rank_p95([worst_gap_ms(trial, r) for r in steady])


def table(doc, inputs) -> str:
    rows = ["| workload | variant | exact vs baseline (min) | makespan ms | p95 TTFT ms | p95 worst gap ms | peak MiB "
            "| ratio B/2T |",
            "|---|---|---|---|---|---|---|---|"]
    for w in ("burst", "pressure"):
        reqs = inputs[w]
        steady = [r["request_id"] for r in reqs if r.get("steady")]
        oracle_like = {v: trials(doc, w, v) for v in VARIANTS}
        base_tokens = oracle_like["baseline"][0].token_ids  # the baseline is checked against the oracle by run_practice
        med = {}
        for v in VARIANTS:
            ts = oracle_like[v]
            exact = min(sum(t.token_ids[r] == base_tokens[r] for r in base_tokens) / len(base_tokens) for t in ts)
            m = {"exact": exact,
                 "makespan": statistics.median(makespan_ms(t) for t in ts),
                 "ttft": statistics.median(nearest_rank_p95(list(ttft_ms(t).values())) for t in ts),
                 "gap": statistics.median(p95_gap(t, steady) for t in ts) if steady else None,
                 "peak": max(t.peak_allocated_mib for t in ts)}
            med[v] = m
        key = "gap" if steady else "ttft"
        for v in VARIANTS:
            m = med[v]
            ratio = "" if v == "baseline" else f"{med['baseline'][key] / (2 * m[key]):.2f}"
            gap = "—" if m["gap"] is None else f"{m['gap']:,.1f}"
            rows.append(f"| {w} | {v} | {m['exact']:.3f} | {m['makespan']:,.0f} | {m['ttft']:,.0f} | {gap} | "
                        f"{m['peak']:,.0f} | {ratio} |")
    return "\n".join(rows) + "\n"


def burst_ttft(doc, inputs, out):
    reqs = sorted(inputs["burst"], key=lambda r: (r["arrival_ms"], inputs["burst"].index(r)))
    ids = [r["request_id"] for r in reqs]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    width = 0.26
    for k, v in enumerate(VARIANTS):
        per = [ttft_ms(t) for t in trials(doc, "burst", v)]
        med = [statistics.median(p[r] for p in per) / 1000 for r in ids]
        lo = [min(p[r] for p in per) / 1000 for r in ids]
        hi = [max(p[r] for p in per) / 1000 for r in ids]
        xs = [i + (k - 1) * (width + 0.02) for i in range(len(ids))]
        ax.bar(xs, med, width, color=COLOR[v], label=LABEL[v], edgecolor="#fcfcfb", linewidth=0.8)
        ax.vlines(xs, lo, hi, color=INK, linewidth=0.7)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{r['request_id']}\n{len(r['prompt_ids'])} t\n+{r['arrival_ms']} ms" for r in reqs],
                       fontsize=6.5, color=MUTED)
    ax.set_ylabel("TTFT (s)", color=INK, fontsize=9)
    ax.set_title("Public Burst: time to first token per request (median of 3 trials, min–max)", fontsize=10,
                 color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def pressure_timelines(doc, inputs, out):
    reqs = inputs["pressure"]
    steady = [r["request_id"] for r in reqs if r.get("steady")]
    delayed = [r["request_id"] for r in reqs if not r.get("steady")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), dpi=200, sharex=True, sharey=True)
    for ax, v in zip(axes, VARIANTS):
        ts = trials(doc, "pressure", v)
        t = sorted(ts, key=lambda x: p95_gap(x, steady))[len(ts) // 2]  # the trial with the median worst gap
        trig = min(t.scheduled_arrival_ms[r] for r in delayed)
        for r in steady:
            c = [x / 1000 for x in t.commit_ms[r]]
            ax.step(c, range(1, len(c) + 1), where="post", color=COLOR[v], linewidth=1.2, alpha=0.9)
        firsts = [t.commit_ms[r][0] / 1000 for r in delayed]
        ax.plot(firsts, [-2] * len(firsts), "|", color=INK, markersize=8)
        ax.axvline(trig / 1000, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(trig / 1000 + 0.1, 46, "trigger", fontsize=7, color=MUTED)
        ax.set_title(f"{LABEL[v]}: p95 worst gap {p95_gap(t, steady):.0f} ms", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("time since replay start (s)", fontsize=8, color=INK)
        style(ax)
    axes[0].set_ylabel("steady tokens committed (4 streams)", fontsize=8, color=INK)
    fig.text(0.01, 0.005, "Ticks below the axis: first tokens of the 8 delayed 768-token requests.", fontsize=7,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def pressure_gaps(doc, inputs, out):
    steady = [r["request_id"] for r in inputs["pressure"] if r.get("steady")]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    for v in VARIANTS:
        gaps = sorted(b - a for t in trials(doc, "pressure", v) for r in steady
                      for a, b in zip(t.commit_ms[r], t.commit_ms[r][1:]))
        n = len(gaps)
        ax.step(gaps, [(i + 1) / n for i in range(n)], where="post", color=COLOR[v], linewidth=1.6,
                label=f"{LABEL[v]}: median {statistics.median(gaps):.0f} ms, max {gaps[-1]:.0f} ms")
    ax.set_xlabel("gap between consecutive tokens of a steady stream (ms)", fontsize=8, color=INK)
    ax.set_ylabel("fraction of gaps ≤ x", fontsize=8, color=INK)
    ax.set_title("Public Pressure: steady-stream inter-token gaps (all 3 trials)", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--practice", type=Path, default=Path("results/practice.json"))
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    doc = json.loads(args.practice.read_text(encoding="utf-8"))
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    md = table(doc, inputs)
    (args.out / "practice-table.md").write_text(md, encoding="utf-8")
    print(md)
    burst_ttft(doc, inputs, args.out / "burst-ttft.png")
    pressure_timelines(doc, inputs, args.out / "pressure-timelines.png")
    pressure_gaps(doc, inputs, args.out / "pressure-gaps.png")
    print(f"wrote {args.out}/: practice-table.md, burst-ttft.png, pressure-timelines.png, pressure-gaps.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
