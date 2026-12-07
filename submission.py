"""Benchmark adapter: `make_engine(context, variant)` returns a fresh engine for one replay.

Both variants use the exact execution backend (engine/backend.py) and the KV-cache manager (engine/kv_cache.py).
Phase 3: both use the reference engine's scheduling order; Phase 4 changes the optimized variant's policy and the
ablation removes exactly that mechanism.
"""

from __future__ import annotations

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
    from engine.engine import Engine as _Engine
    from engine.scheduler import BaselineOrder

    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    return _Engine(context, policy=BaselineOrder())
