"""Variant settings for make_engine. The ablation differs from the optimized variant in exactly one mechanism.

Primary mechanism (Phase 4, decided 2026-12-11): **reuse** (`reuse`). KV computed earlier in the same replay is
copied instead of recomputed: prompt prefixes that end on a 128-token chunk boundary, or a whole repeated prompt (its
first token is then the stored boundary token). The ablation turns reuse off and recomputes every chunk. Everything
else is shared: graph decoders, concurrent decodes, the reference scheduling order.

Off in both variants, still available as switches for experiments (scripts.run_suite --set variant.field=value):
- `prefill_overlap`: chunks on their own stream beside the decodes. Exact, but on the T4 the step was only
  0.93–0.97 × serial at 7 decodes and each decode ~9 % slower, with no Pressure gain beyond noise (dropped 2026-12-11).
- `budget_ms` / `force_every`: step budget. Slowed Burst (b_max_load TTFT +10 %, chunks skipped in 121 of 255 steps)
  without a Pressure gain beyond noise.
- `yield_first`: pauses steady streams on valid Pressure traces.
"""

OPTIMIZED = {
    "reuse": True,  # primary mechanism: reuse KV (and first tokens) computed earlier in this replay
    "prefix_store_mib": 1536.0,  # LRU cap for completed requests' KV kept for reuse
    "prefill_overlap": False,  # prefill chunks beside the decodes (dropped)
    "budget_ms": None,  # step budget (None = off): this step's chunk time + next step's decode time
    "force_every": None,  # progress guarantee: at least one chunk every N steps when prefill is pending
    "yield_first": False,  # yield the slot right after the first token if a request is waiting
}

ABLATION = {**OPTIMIZED, "reuse": False}  # primary mechanism off: every chunk is computed


def settings(variant: str) -> dict:
    if variant == "optimized":
        return dict(OPTIMIZED)
    if variant == "ablation":
        return dict(ABLATION)
    raise ValueError(f"unknown variant {variant!r}")
