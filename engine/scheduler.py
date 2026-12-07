"""Scheduling policies: decide what each step runs; never execute anything themselves.

A policy looks at the engine's queue and live requests and returns a StepPlan. The engine applies admissions,
then runs the plan's decodes and prefill chunks through the backend in that order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class StepPlan:
    admit: list = field(default_factory=list)  # queued requests to admit, in order (KV is allocated)
    decode: list = field(default_factory=list)  # live requests to decode one token each, in this order
    prefill: list = field(default_factory=list)  # live requests to run one 128-token chunk each, in this order


class SchedulerState(Protocol):
    queue: list  # arrived, not yet admitted, in arrival order
    active: list  # admitted and unfinished, in admission order
    max_active: int


class Policy(Protocol):
    def plan(self, state: SchedulerState) -> StepPlan: ...


class BaselineOrder:
    """The reference engine's semantics: FIFO admission up to `max_active`; decode every decoding request in
    admission order; then one prefill chunk for the oldest admitted request still in prefill."""

    def plan(self, state: SchedulerState) -> StepPlan:
        free = state.max_active - len(state.active)
        admit = state.queue[:max(0, free)]
        live = state.active + admit
        decode = [r for r in state.active if r.tokens]  # newly admitted requests cannot be decoding yet
        prefilling = next((r for r in live if not r.tokens), None)
        return StepPlan(admit=admit, decode=decode, prefill=[prefilling] if prefilling is not None else [])
