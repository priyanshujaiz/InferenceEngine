"""Benchmark metrics, computed from committed tokens and driver timestamps as the judge does."""

from __future__ import annotations

import statistics

from harness.driver import Trial


def nearest_rank_p95(values: list[float]) -> float:
    """Value at one-based index ceil(0.95 * n) of the sorted values (integer arithmetic, no float rounding)."""
    if not values:
        raise ValueError("no values")
    xs = sorted(values)
    k = -(-95 * len(xs) // 100)
    return xs[k - 1]


def ttft_ms(trial: Trial) -> dict[str, float]:
    return {r: trial.commit_ms[r][0] - trial.scheduled_arrival_ms[r] for r in trial.commit_ms if trial.commit_ms[r]}


def worst_gap_ms(trial: Trial, request_id: str) -> float:
    c = trial.commit_ms[request_id]
    if len(c) < 2:
        raise ValueError(f"{request_id} has fewer than two commits")
    return max(b - a for a, b in zip(c, c[1:]))


def makespan_ms(trial: Trial) -> float:
    last = max(c[-1] for c in trial.commit_ms.values() if c)
    return last - min(trial.scheduled_arrival_ms.values())


def exact_fraction(trial: Trial, oracle: dict[str, list[int]]) -> float:
    return sum(trial.token_ids.get(r) == toks for r, toks in oracle.items()) / len(oracle)


def summarize_trial(trial: Trial, oracle: dict[str, list[int]], steady_ids: list[str] | None = None) -> dict:
    """Per-trial metrics. Pass `steady_ids` for Pressure to get the worst-gap metric."""
    out = {"ok": trial.ok, "error": trial.error, "exact_fraction": exact_fraction(trial, oracle)}
    if not trial.ok:
        return out
    out["makespan_ms"] = makespan_ms(trial)
    out["p95_ttft_ms"] = nearest_rank_p95(list(ttft_ms(trial).values()))
    if steady_ids:
        gaps = {r: worst_gap_ms(trial, r) for r in steady_ids}
        out["steady_worst_gap_ms"] = gaps
        out["p95_worst_gap_ms"] = nearest_rank_p95(list(gaps.values()))
    if trial.peak_allocated_mib is not None:
        out["peak_allocated_mib"] = trial.peak_allocated_mib
    return out


def summarize_variant(trial_summaries: list[dict]) -> dict:
    """Judge-style aggregate over trials: lowest exact fraction, medians of the timing metrics."""
    out = {
        "trials": len(trial_summaries),
        "all_ok": all(s["ok"] for s in trial_summaries),
        "min_exact_fraction": min(s["exact_fraction"] for s in trial_summaries),
    }
    for key in ("makespan_ms", "p95_ttft_ms", "p95_worst_gap_ms"):
        vals = [s[key] for s in trial_summaries if key in s]
        if vals and len(vals) == len(trial_summaries):
            out[f"median_{key}"] = statistics.median(vals)
    peaks = [s["peak_allocated_mib"] for s in trial_summaries if "peak_allocated_mib" in s]
    if peaks:
        out["max_peak_allocated_mib"] = max(peaks)
    return out
