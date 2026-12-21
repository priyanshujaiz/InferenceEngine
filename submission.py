"""Benchmark adapter: `make_engine(context, variant)` returns a fresh engine for one replay.

Both variants use the exact execution backend (engine/backend.py), the KV-cache manager and prefix store
(engine/kv_cache.py) and the TwoClock scheduler (engine/scheduler.py). Their settings are in engine/config.py; the
ablation switches off exactly one mechanism.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    from engine.config import settings
    from engine.engine import Engine as _Engine
    from engine.scheduler import TwoClock

    # Python's first full garbage collection after the model is loaded walks ~365k objects and frees load-time
    # garbage: 2.8 s, which landed inside a timed replay (a 3 s stall in a Pressure trace). The factory runs before
    # the clock starts, so collect here and freeze the survivors (model, compiled graphs): later collections only
    # walk objects created after this point and take milliseconds. Process setup, not request or prompt state.
    gc.collect()
    gc.freeze()

    cfg = settings(variant)
    policy = TwoClock(budget_ms=cfg["budget_ms"], force_every=cfg["force_every"], yield_first=cfg["yield_first"],
                      one_token_decode=cfg["one_token_decode"])
    return _Engine(context, policy, prefix_reuse=cfg["reuse"], prefix_store_mib=cfg["prefix_store_mib"],
                   prefill_overlap=cfg["prefill_overlap"], output_reuse=cfg["output_reuse"],
                   chunk_wait=cfg["chunk_wait"], prefill_graphs=cfg["prefill_graphs"])
