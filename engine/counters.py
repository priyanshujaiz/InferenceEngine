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
    prefill_chunks: int  # chunks computed in this step (chunks whose KV was copied are in chunks_skipped)
    admitted: int
    queued: int  # still waiting after admission
    active: int  # holding a slot after the step
    emitted: int
    paused: int = 0  # requests that yielded their slot in this step
    reused_tokens: int = 0  # prompt positions copied from the prefix store in this step
    chunks_skipped: int = 0  # prompt chunks not computed in this step because their KV was copied
    output_reused: int = 0  # output tokens committed from an earlier identical prompt's output (no forward)
    one_token_prefills: int = 0  # whole one-token prompts computed by graph decoders beside the decodes
    paused_total: int = 0  # requests holding KV without a slot after the step
    retained_mib: float = 0.0  # completed requests' KV kept for prefix reuse
    # host time per phase (ms). Prefix copies are asynchronous, so their GPU time lands in the next phase that waits.
    admit_ms: float = 0.0  # policy.admit + KV allocation + prefix reuse at admission
    decode_ms: float = 0.0  # concurrent decodes, until the last token is host-ready
    prefill_ms: float = 0.0  # prefill chunks, host time (a non-final chunk is only launched, not waited for)
    retire_ms: float = 0.0  # releasing finished requests


class Counters:
    def __init__(self):
        self.origin = time.perf_counter()
        self.steps: list[StepRecord] = []
        self.requests: dict[str, dict] = {}  # per completed request: reuse and first-token step (for the report)

    def now_ms(self) -> float:
        return (time.perf_counter() - self.origin) * 1000.0

    def record(self, **fields) -> None:
        self.steps.append(StepRecord(**fields))

    def finish_request(self, request_id: str, **fields) -> None:
        self.requests[request_id] = fields

    def to_json(self) -> list[dict]:
        return [asdict(s) for s in self.steps]
