"""Variant settings for make_engine. The ablation differs from the optimized variant in exactly one mechanism.

PROVISIONAL (2026-12-08): the primary mechanism is being chosen with the real-engine suite (scripts/run_suite.py),
comparing yield-after-first-token and the step budget with a progress guarantee. Prefix reuse is on in both
variants. scripts.run_suite can override any field with --set variant.field=value.
"""

OPTIMIZED = {
    "budget_ms": 120.0,  # step budget (None = off): this step's chunk time + next step's decode time
    "force_every": 2,  # progress guarantee: at least one chunk every N steps when prefill is pending
    "yield_first": False,  # yield the slot right after the first token if a request is waiting
    "prefix_reuse": True,
    "prefix_store_mib": 1536.0,  # LRU cap for completed requests' KV kept for reuse
}

ABLATION = {**OPTIMIZED, "budget_ms": None, "force_every": None}  # primary mechanism off


def settings(variant: str) -> dict:
    if variant == "optimized":
        return dict(OPTIMIZED)
    if variant == "ablation":
        return dict(ABLATION)
    raise ValueError(f"unknown variant {variant!r}")
