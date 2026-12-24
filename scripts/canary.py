"""Official Qwen canary (public-oracle.json): one 16-token prompt, 4 reference token IDs from the organizers' T4.

Runs the request through the oracle, the baseline and both submitted variants (warmup, then a fresh engine, as in
the practice run) and compares every output with the organizers' expected tokens. It also prints our environment
next to the one the canary was recorded on: a mismatch on a non-T4 GPU or another stack is reported, not an error.

    python -m scripts.canary [--canary public-oracle.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.driver import timed_replay
from scripts.run_practice import engine_factory

ENV_KEYS = ("gpu", "torch", "transformers")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canary", type=Path, default=Path("public-oracle.json"))
    args = ap.parse_args()
    canary = json.loads(args.canary.read_text(encoding="utf-8"))
    expected = canary["expected_token_ids"]
    request = canary["request"]

    from engine.oracle import oracle_for_requests
    from harness.context import TARGET_REVISION, environment, load_context

    if canary["revision"] != TARGET_REVISION:
        raise SystemExit(f"canary revision {canary['revision']} differs from the pinned {TARGET_REVISION}")
    context = load_context()
    env = environment()
    for key in ENV_KEYS:
        same = "same" if env.get(key) == canary.get(key) else "DIFFERENT"
        print(f"{key:<13} ours {env.get(key)!s:<16} canary {canary.get(key)!s:<16} {same}")

    results = {"oracle": oracle_for_requests(context.target, context.device, [request])[request["request_id"]]}
    for variant in ("baseline", "optimized", "ablation"):
        trial = timed_replay(engine_factory(context, variant), [request], pressure=False, device=context.device)
        results[variant] = trial.token_ids[request["request_id"]] if trial.ok else f"ERROR {trial.error}"
    ok = True
    print(f"expected      {expected}")
    for name, tokens in results.items():
        match = tokens == expected
        ok &= match
        print(f"{name:<13} {tokens}  {'match' if match else 'MISMATCH'}")
    print("CANARY OK" if ok else "CANARY MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
