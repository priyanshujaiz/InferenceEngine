"""Scheduling policies: decide what each step runs; never execute anything themselves.

A step is planned in two parts. `admit(state)` picks queued or paused requests for free slots; the engine admits
them (allocating KV and applying prefix reuse). `work(state)` then picks the decodes and prefill chunks; the engine
runs the decodes first (concurrently), then the chunks in order.

TwoClock has three switches. With all of them off it is the reference engine's order exactly (FIFO admission up to
`max_active`; decode every request that was already decoding, in admission order; one chunk for the oldest admitted
request still in prefill).

- `budget_ms`: Sarathi-inspired step budget. A decoding stream's gap spans this step's chunks plus the next step's
  decodes, so chunks are added only while (planned chunk time + predicted next-step decode time) ≤ budget.
  Costs are learned online by the engine (Costs) from the T4 priors.
- `force_every`: progress guarantee. If no chunk ran in the last `force_every - 1` steps, the first chunk of this
  step runs regardless of the budget, so prefill can never starve.
- `one_token_decode`: a whole one-token prompt is computed by a graph decoder, concurrently with the step's decodes,
  instead of waiting for its turn in the one-chunk-per-step prefill order. A one-token prompt's prefill is the same
  arithmetic as a decode at position 0 (our forward already uses the decode attention form for a 1-token chunk), so
  the logits are bit-identical (verified); only longer prompts' chunks need the prefill path.
- `yield_first`: FastServe-inspired preemption. Right after a request's first token, if a request is waiting for a
  slot, it pauses (keeps its KV, frees its slot); paused requests are re-admitted FIFO after queued ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

# T4 priors (docs/numerics.md): n concurrent single-request graph decodes, one 128-token chunk; host overhead per step
T4_DECODE_MS = {0: 0.0, 1: 21.0, 2: 36.0, 3: 52.0, 4: 67.0, 5: 83.0, 6: 99.0, 7: 115.0, 8: 131.0}
T4_CHUNK_MS = 36.0


class Costs:
    """Running estimates of forward costs on this GPU (exponential moving average of measured times)."""

    def __init__(self, max_active: int, alpha: float = 0.3):
        self.alpha = alpha
        self.decode_ms = {n: T4_DECODE_MS.get(n, T4_DECODE_MS[8] * n / 8) for n in range(max_active + 1)}
        self.chunk_ms = T4_CHUNK_MS

    def observe_decode(self, n: int, ms: float) -> None:
        if n:
            self.decode_ms[n] += self.alpha * (ms - self.decode_ms[n])

    def observe_chunk(self, ms: float) -> None:
        self.chunk_ms += self.alpha * (ms - self.chunk_ms)


@dataclass
class StepPlan:
    decode: list = field(default_factory=list)  # live requests to decode one token each, in this order
    prefill: list = field(default_factory=list)  # one entry per 128-token chunk, in order (a request may repeat)
    first: list = field(default_factory=list)  # whole one-token prompts computed by graph decoders this step


class SchedulerState(Protocol):
    queue: list  # arrived, never admitted, arrival order
    paused: list  # admitted before, holding KV but no slot, pause order
    active: list  # holding a slot, admission order
    max_active: int
    step_index: int
    costs: Costs


class TwoClock:
    def __init__(self, budget_ms: float | None = None, force_every: int | None = None, yield_first: bool = False,
                 one_token_decode: bool = False):
        self.budget_ms = budget_ms
        self.force_every = force_every
        self.yield_first = yield_first
        self.one_token_decode = one_token_decode
        self._steps_since_chunk = 0

    def admit(self, state: SchedulerState) -> list:
        free = state.max_active - len(state.active)
        return (state.queue + state.paused)[:max(0, free)]

    def should_yield(self, state: SchedulerState) -> bool:
        """Called right after a request's first token."""
        return self.yield_first and bool(state.queue)

    def work(self, state: SchedulerState) -> StepPlan:
        # requests with a first token from an earlier step and tokens still to produce; repeats still committing an
        # earlier request's output do not decode (and may have finished from it at the start of this step)
        decode = [r for r in state.active
                  if r.tokens and not r.done and r.follow is None and r.decode_from <= state.step_index]
        prefilling = [r for r in state.active if not r.tokens]
        first = []
        if self.one_token_decode:
            first = [r for r in prefilling if len(r.prompt_ids) == 1 and r.prefilled == 0]
            prefilling = [r for r in prefilling if not (len(r.prompt_ids) == 1 and r.prefilled == 0)]
        chunks = []
        if self.budget_ms is None:
            chunks = prefilling[:1]
        else:
            remaining = {id(r): r.chunks_left for r in prefilling}
            decoding_next = len([r for r in state.active if r.tokens])  # incl. first tokens from this step's admission
            new_decoders = 0  # requests whose first token comes from a chunk planned in this step
            chunk_time = 0.0
            queue_waiting = bool(state.queue)
            for r in prefilling:
                while remaining[id(r)] > 0:
                    finishing = remaining[id(r)] == 1 and not (self.yield_first and queue_waiting)
                    live = decoding_next + new_decoders
                    n_next = min(state.max_active, live + finishing)
                    forced = (not chunks and self.force_every is not None
                              and self._steps_since_chunk + 1 >= self.force_every)
                    if live and not forced and \
                            chunk_time + state.costs.chunk_ms + state.costs.decode_ms[n_next] > self.budget_ms:
                        break
                    chunks.append(r)
                    chunk_time += state.costs.chunk_ms
                    remaining[id(r)] -= 1
                    new_decoders += finishing and remaining[id(r)] == 0
                else:
                    continue
                break  # budget reached: keep prefill in admission order, do not skip ahead
        self._steps_since_chunk = 0 if chunks else self._steps_since_chunk + 1
        return StepPlan(decode=decode, prefill=chunks, first=first)


BaselineOrder = TwoClock  # all switches off = the reference engine's order
