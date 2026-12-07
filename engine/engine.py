"""The optimized engine: scheduler, KV-cache manager and execution backend behind one `step(arrivals, emit)`.

    step:  queue arrivals → policy.plan(state) → admit (allocate KV) → backend decodes (emit each token as it is
           ready) → backend prefill chunks (emit first tokens) → retire finished requests (release KV) → counters

Everything request-specific lives in this object (queue, live requests, CacheManager, counters), so every
`make_engine` starts empty. Shared per-process resources (graph decoders, streams) come from engine.runtime and are
reset on creation.
"""

from __future__ import annotations

from typing import Callable

import torch

from engine.backend import ExactBackend
from engine.counters import Counters
from engine.kv_cache import CacheManager
from engine.runtime import get_runtime
from engine.scheduler import Policy


class LiveRequest:
    def __init__(self, request: dict, device):
        self.request_id: str = request["request_id"]
        self.output_tokens: int = request["output_tokens"]
        self.prompt_ids: list[int] = list(request["prompt_ids"])
        self.prompt = torch.tensor(self.prompt_ids, dtype=torch.long, device=device)
        self.prefilled = 0
        self.tokens: list[int] = []
        self.cache = None  # KVCache, set on admission

    @property
    def done(self) -> bool:
        return len(self.tokens) >= self.output_tokens


class Engine:
    def __init__(self, context, policy: Policy):
        self.max_active = context.max_active
        self.runtime = get_runtime(context.target, context.max_active)
        self.backend = ExactBackend(self.runtime)
        self.kv = CacheManager(self.runtime.fwd)
        self.policy = policy
        self.queue: list[LiveRequest] = []  # arrived, not admitted (no KV yet), arrival order
        self.active: list[LiveRequest] = []
        self.counters = Counters()

    def _commit(self, req: LiveRequest, token: int, emit: Callable[[str, int], None]) -> None:
        req.tokens.append(token)
        emit(req.request_id, token)

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        start = self.counters.now_ms()
        with torch.inference_mode():
            self.queue.extend(LiveRequest(r, self.runtime.fwd.device) for r in arrivals)
        plan = self.policy.plan(self)
        emitted = 0
        with torch.inference_mode():
            admitted = {id(r) for r in plan.admit}
            self.queue = [r for r in self.queue if id(r) not in admitted]
            for live in plan.admit:
                live.cache = self.kv.allocate(live.request_id, len(live.prompt_ids) + live.output_tokens)
                self.active.append(live)
            for req, token in self.backend.decode(plan.decode):
                self._commit(req, token, emit)
                emitted += 1
            for req in plan.prefill:
                token = self.backend.prefill_chunk(req)
                if token is not None:
                    self._commit(req, token, emit)
                    emitted += 1
        for req in [r for r in self.active if r.done]:
            self.kv.release(req.request_id)
            req.cache = None
        self.active = [r for r in self.active if not r.done]
        self.counters.record(start_ms=start, duration_ms=self.counters.now_ms() - start, decodes=len(plan.decode),
                             prefill_chunks=len(plan.prefill), admitted=len(plan.admit), queued=len(self.queue),
                             active=len(self.active), emitted=emitted)
