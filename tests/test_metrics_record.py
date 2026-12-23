"""Metrics against hand-computed values, and the practice.json format."""

import json

import pytest

from harness.driver import Trial
from harness.metrics import (exact_fraction, makespan_ms, nearest_rank_p95, summarize_trial, summarize_variant,
                             ttft_ms, worst_gap_ms)
from harness.record import update_results, validate


@pytest.mark.parametrize("n,index", [(1, 1), (4, 4), (12, 12), (19, 19), (20, 19), (24, 23), (40, 38)])
def test_nearest_rank_index(n, index):
    assert nearest_rank_p95(list(range(1, n + 1))) == index


def make_trial():
    return Trial(
        token_ids={"a": [1, 2, 3], "b": [4, 5]},
        scheduled_arrival_ms={"a": 0.0, "b": 100.0},
        commit_ms={"a": [50.0, 60.0, 95.0], "b": [130.0, 200.0]},
        peak_allocated_mib=3100.0,
    )


def test_trial_metrics():
    t = make_trial()
    assert ttft_ms(t) == {"a": 50.0, "b": 30.0}
    assert worst_gap_ms(t, "a") == 35.0 and worst_gap_ms(t, "b") == 70.0
    assert makespan_ms(t) == 200.0
    assert exact_fraction(t, {"a": [1, 2, 3], "b": [4, 6]}) == 0.5
    s = summarize_trial(t, {"a": [1, 2, 3], "b": [4, 5]}, steady_ids=["a", "b"])
    assert s["p95_ttft_ms"] == 50.0 and s["p95_worst_gap_ms"] == 70.0 and s["exact_fraction"] == 1.0
    agg = summarize_variant([s, {**s, "p95_ttft_ms": 10.0, "exact_fraction": 0.5}, s])
    assert agg["median_p95_ttft_ms"] == 50.0 and agg["min_exact_fraction"] == 0.5


def test_results_file_roundtrip(tmp_path):
    env = {"gpu": "Tesla T4", "torch": "2.12.0+cu126", "transformers": "5.15.1", "target_revision": "x"}
    path = tmp_path / "practice.json"
    for w in ("burst", "pressure"):
        for v in ("baseline", "optimized", "ablation"):
            update_results(path, env, w, v, [make_trial()] * 3)
    doc = json.loads(path.read_text())
    assert validate(doc) == []
    assert set(doc["workloads"]["burst"]["baseline"]["trials"][0]) == {
        "peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"}

    doc["workloads"]["burst"]["baseline"]["trials"][0]["commit_ms"]["a"].pop()
    del doc["environment"]["gpu"]
    problems = validate(doc)
    assert any("environment.gpu" in p for p in problems) and any("commit times" in p for p in problems)

    with pytest.raises(ValueError):
        update_results(path, {**env, "gpu": "A100"}, "burst", "baseline", [make_trial()])


def test_validate_reports_differing_request_ids():
    trial = {"peak_allocated_mib": 1.0, "token_ids": {"a": [1], "b": [2]}, "scheduled_arrival_ms": {"a": 0.0, "b": 0.0},
             "commit_ms": {"a": [5.0]}}  # b's commit times missing
    doc = {"environment": {"gpu": "g", "torch": "t", "transformers": "x", "target_revision": "r"},
           "workloads": {"burst": {"baseline": {"trials": [trial]}}}}
    problems = validate(doc, complete=False, trials=1)
    assert problems == ["workloads.burst.baseline.trials[0]: request IDs differ between fields"]
