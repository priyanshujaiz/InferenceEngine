"""Per-step counters: what each step ran and how long it took (host clock), for the report's
measurement-to-mechanism evidence. Cheap enough to stay on in timed runs."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass


@dataclass
class StepRecord:
    start_ms: float  # host time since the engine was created
    duration_ms: float
    decodes: int
    prefill_chunks: int
    admitted: int
    queued: int  # still waiting after admission
    active: int  # holding a slot after the step
    emitted: int
    paused: int = 0  # requests that yielded their slot in this step
    reused_tokens: int = 0  # prompt positions copied from the prefix store in this step
    paused_total: int = 0  # requests holding KV without a slot after the step
    retained_mib: float = 0.0  # completed requests' KV kept for prefix reuse


class Counters:
    def __init__(self):
        self.origin = time.perf_counter()
        self.steps: list[StepRecord] = []

    def now_ms(self) -> float:
        return (time.perf_counter() - self.origin) * 1000.0

    def record(self, **fields) -> None:
        self.steps.append(StepRecord(**fields))

    def to_json(self) -> list[dict]:
        return [asdict(s) for s in self.steps]
