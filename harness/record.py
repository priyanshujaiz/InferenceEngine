"""Write and validate results/practice.json in the format required by the participant brief.

{
  "environment": {"gpu", "torch", "transformers", "target_revision"},
  "workloads": {
    "burst" | "pressure": {
      "baseline" | "optimized" | "ablation": {
        "trials": [ {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"} x 3 ]
      }
    }
  }
}
Times are elapsed milliseconds from the start of that replay. `token_ids`, `scheduled_arrival_ms` and `commit_ms`
are keyed by request ID.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness.driver import Trial

WORKLOADS = ("burst", "pressure")
VARIANTS = ("baseline", "optimized", "ablation")
ENV_KEYS = ("gpu", "torch", "transformers", "target_revision")
TRIAL_KEYS = ("peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms")


def trial_record(trial: Trial) -> dict:
    return {
        "peak_allocated_mib": trial.peak_allocated_mib,
        "token_ids": trial.token_ids,
        "scheduled_arrival_ms": trial.scheduled_arrival_ms,
        "commit_ms": trial.commit_ms,
    }


def update_results(path: Path, environment: dict, workload: str, variant: str, trials: list[Trial]) -> dict:
    """Insert or replace one workload/variant in the results file, keeping the others."""
    if workload not in WORKLOADS or variant not in VARIANTS:
        raise ValueError(f"unknown workload/variant {workload}/{variant}")
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"workloads": {}}
    if doc.get("environment", environment) != environment:
        raise ValueError(f"{path} was recorded in a different environment: {doc['environment']}")
    doc["environment"] = environment
    doc["workloads"].setdefault(workload, {})[variant] = {"trials": [trial_record(t) for t in trials]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return doc


def validate(doc: dict, *, complete: bool = True, trials: int = 3) -> list[str]:
    """Return a list of problems; empty means valid. `complete` requires every workload and variant."""
    problems = []
    env = doc.get("environment", {})
    problems += [f"environment.{k} missing" for k in ENV_KEYS if k not in env]
    workloads = doc.get("workloads", {})
    for w in WORKLOADS:
        for v in VARIANTS:
            entry = workloads.get(w, {}).get(v)
            if entry is None:
                if complete:
                    problems.append(f"workloads.{w}.{v} missing")
                continue
            ts = entry.get("trials", [])
            if len(ts) != trials:
                problems.append(f"workloads.{w}.{v}: {len(ts)} trials, expected {trials}")
            for i, t in enumerate(ts):
                where = f"workloads.{w}.{v}.trials[{i}]"
                problems += [f"{where}.{k} missing" for k in TRIAL_KEYS if k not in t]
                if any(k not in t for k in TRIAL_KEYS):
                    continue
                if not isinstance(t["peak_allocated_mib"], (int, float)):
                    problems.append(f"{where}.peak_allocated_mib is not a number")
                ids = set(t["token_ids"])
                if set(t["scheduled_arrival_ms"]) != ids or set(t["commit_ms"]) != ids:
                    problems.append(f"{where}: request IDs differ between fields")
                for rid in ids & set(t["commit_ms"]):
                    if len(t["commit_ms"][rid]) != len(t["token_ids"][rid]):
                        problems.append(f"{where}: {rid} has {len(t['token_ids'][rid])} tokens but "
                                        f"{len(t['commit_ms'][rid])} commit times")
                    if not all(type(x) is int for x in t["token_ids"][rid]):
                        problems.append(f"{where}: {rid} has non-integer token IDs")
    for w in workloads:
        if w not in WORKLOADS:
            problems.append(f"unexpected workload {w}")
        for v in workloads[w]:
            if v not in VARIANTS:
                problems.append(f"unexpected variant {w}.{v}")
    return problems
