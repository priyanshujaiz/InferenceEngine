"""Target-only reference engine, exactly as specified in the participant brief.

Admit FIFO up to `max_active` requests. Each step: decode one token for every already-decoding request in admission
order, then run one 128-token prefill chunk for the oldest request still in prefill. One request per forward. The
first token comes from the final prefill chunk's logits and is fed into the next decode forward.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import torch

from engine.runner import SingleSequence


class _Active:
    def __init__(self, request: dict, device: str):
        self.request_id = request["request_id"]
        self.output_tokens = request["output_tokens"]
        self.seq = SingleSequence(request["prompt_ids"], device)
        self.tokens: list[int] = []

    @property
    def decoding(self) -> bool:
        return bool(self.tokens)

    @property
    def done(self) -> bool:
        return len(self.tokens) == self.output_tokens


class BaselineEngine:
    def __init__(self, context):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.queue: deque[dict] = deque()
        self.active: list[_Active] = []  # admission order

    def _commit(self, req: _Active, token: int, emit: Callable[[str, int], None]) -> None:
        req.tokens.append(token)
        emit(req.request_id, token)

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(_Active(self.queue.popleft(), self.device))

        with torch.inference_mode():
            for req in [r for r in self.active if r.decoding]:
                self._commit(req, req.seq.decode_step(self.model, req.tokens[-1]), emit)

            prefilling = next((r for r in self.active if not r.decoding), None)
            if prefilling is not None:
                token = prefilling.seq.prefill_step(self.model)
                if token is not None:
                    self._commit(prefilling, token, emit)

        self.active = [r for r in self.active if not r.done]
