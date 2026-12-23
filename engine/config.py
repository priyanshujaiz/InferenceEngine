"""Variant settings for make_engine. The ablation differs from the optimized variant in exactly one mechanism.

Primary mechanism (chosen 2026-12-11 by measurement): **reuse** (`reuse`). KV computed earlier in the same replay is
copied instead of recomputed: prompt prefixes that end on a 128-token chunk boundary, or a whole repeated prompt (its
first token is then the stored boundary token). With `output_reuse` (a sub-flag, so it can be turned off alone), an
exact repeat of a prompt seen earlier in the replay commits that request's output tokens (at most 8 per step, as soon as
they exist, also while the original is still running) and decodes only tokens beyond them, from a copy of its KV.
Greedy output depends only on the prompt and our forwards are bit-identical to the oracle's, so this is exact. The
store is created empty by every make_engine. The ablation turns reuse off: every chunk and every token is computed.
Everything else is shared: graph decoders, concurrent decodes, the reference scheduling order, and the one-token fast
path (`one_token_decode`: a whole one-token prompt is computed by a graph decoder beside the decodes instead of
waiting for its turn in the prefill order; bit-identical, since it is the same arithmetic as a decode at position 0),
and `prefill_graphs` (every prefill chunk runs as piecewise CUDA graphs of its exact length 1..128, attention eager
between pieces; no padding, so every matrix keeps the oracle's shape; bit-identical to the eager chunk forward).

Off in both variants, still available as switches for experiments (scripts.run_suite --set variant.field=value):
- `prefill_overlap`: chunks on their own stream beside the decodes. Exact, but on the T4 the step was only
  0.93–0.97 × serial at 7 decodes and each decode ~9 % slower, with no Pressure gain beyond noise (dropped 2026-12-11).
- `budget_ms` / `force_every`: step budget. Slowed Burst (b_max_load TTFT +10 %, chunks skipped in 121 of 255 steps)
  without a Pressure gain beyond noise.
- `yield_first`: pauses steady streams on valid Pressure traces.
"""

OPTIMIZED = {
    "reuse": True,  # primary mechanism: reuse KV (and first tokens) computed earlier in this replay
    "output_reuse": True,  # sub-flag of reuse: a repeated prompt commits the earlier output, decodes only the rest
    "prefix_store_mib": 1536.0,  # LRU cap for completed requests' KV kept for reuse
    "one_token_decode": True,  # whole one-token prompts computed by graph decoders beside the decodes (both variants)
    "prefill_graphs": True,  # prefill chunks through exact-length piecewise graphs (both variants)
    "chunk_wait": "decoding",  # wait for a non-final chunk: "always", only while requests "decoding", or "never"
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
