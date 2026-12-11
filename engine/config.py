"""Variant settings for make_engine. The ablation differs from the optimized variant in exactly one mechanism.

Primary mechanism (Phase 4, agreed 2026-12-09): **prefill concurrency**: prefill chunks run on their own stream beside
the decodes instead of after them (`prefill_overlap`). The ablation turns it off (Phase 3 order). Everything else is
shared: prefix reuse, graph decoders, concurrent decodes, the scheduling order.

The step budget is off: on the real engine it slowed Burst (b_max_load TTFT +10 %, chunks skipped in 121 of 255
steps) without a Pressure gain beyond noise. Yield is off (it pauses steady streams on valid Pressure traces).
Both stay available for experiments: scripts.run_suite can override any field with --set variant.field=value.
"""

OPTIMIZED = {
    "prefill_overlap": True,  # primary mechanism: prefill chunks run beside the decodes
    "budget_ms": None,  # step budget (None = off): this step's chunk time + next step's decode time
    "force_every": None,  # progress guarantee: at least one chunk every N steps when prefill is pending
    "yield_first": False,  # yield the slot right after the first token if a request is waiting
    "prefix_reuse": True,
    "prefix_store_mib": 1536.0,  # LRU cap for completed requests' KV kept for reuse
}

ABLATION = {**OPTIMIZED, "prefill_overlap": False}  # primary mechanism off


def settings(variant: str) -> dict:
    if variant == "optimized":
        return dict(OPTIMIZED)
    if variant == "ablation":
        return dict(ABLATION)
    raise ValueError(f"unknown variant {variant!r}")
