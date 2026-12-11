"""The optimized engine: scheduler, KV-cache manager and execution backend behind one `step(arrivals, emit)`.

    step:  queue arrivals → policy.admit → admit (allocate KV, reuse a stored prefix, maybe emit a first token)
           → policy.work → decodes, concurrent (emit each token as it is ready) and prefill chunks in order
           (register each chunk boundary in the prefix store; emit first tokens; yield if the policy says so)
           → retire finished requests → update learned costs and counters

    Prefill concurrency (`prefill_overlap`, the primary mechanism): the chunks are launched on their own stream right
    after the decodes, so they run beside them; off (the ablation), they run after the decodes (Phase 3 order).

Everything request-specific lives in this object (queue, live and paused requests, CacheManager, PrefixStore,
policy state, counters), so every `make_engine` starts empty. Shared per-process resources (graph decoders,
streams) come from engine.runtime and are reset on creation.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Callable

import torch

from engine.backend import ExactBackend
from engine.counters import Counters
from engine.kv_cache import CacheManager, PrefixStore
from engine.runner import PREFILL_CHUNK
from engine.runtime import get_runtime
from engine.scheduler import Costs, TwoClock


class LiveRequest:
    def __init__(self, request: dict, device):
        self.request_id: str = request["request_id"]
        self.output_tokens: int = request["output_tokens"]
        self.prompt_ids: list[int] = list(request["prompt_ids"])
        self.prompt = torch.tensor(self.prompt_ids, dtype=torch.long, device=device)
        self.prefilled = 0
        self.tokens: list[int] = []
        self.first_step = -1  # step index of the first token
        self.cache = None  # KVCache, set on first admission
        self.reused = 0  # prompt positions copied from the prefix store

    @property
    def done(self) -> bool:
        return len(self.tokens) >= self.output_tokens

    @property
    def chunks_left(self) -> int:
        return math.ceil((len(self.prompt_ids) - self.prefilled) / PREFILL_CHUNK)


class Engine:
    def __init__(self, context, policy: TwoClock, prefix_reuse: bool = True, prefix_store_mib: float = 1536.0,
                 prefill_overlap: bool = False):
        self.max_active = context.max_active
        self.runtime = get_runtime(context.target, context.max_active)
        self.backend = ExactBackend(self.runtime)
        self.kv = CacheManager(self.runtime.fwd)
        self.store = PrefixStore(int(prefix_store_mib * 2**20)) if prefix_reuse else None
        self.policy = policy
        self.prefill_overlap = prefill_overlap  # primary mechanism: prefill chunks run beside the decodes
        self.costs = Costs(context.max_active)
        self.cuda = self.runtime.cuda
        self.queue: list[LiveRequest] = []  # arrived, never admitted (no KV yet), arrival order
        self.paused: list[LiveRequest] = []  # hold KV, no slot, pause order
        self.active: list[LiveRequest] = []  # hold a slot, admission order
        self.step_index = 0
        self.counters = Counters()

    def _commit(self, req: LiveRequest, token: int, emit: Callable[[str, int], None]) -> None:
        if not req.tokens:
            req.first_step = self.step_index
        req.tokens.append(token)
        emit(req.request_id, token)

    def _admit(self, req: LiveRequest, emit) -> int:
        """Give `req` a slot. New requests get KV and, if possible, a stored prefix. Returns tokens emitted."""
        self.active.append(req)
        if req.cache is not None:  # resuming a paused request
            return 0
        req.cache = self.kv.allocate(req.request_id, len(req.prompt_ids) + req.output_tokens)
        return self._reuse(req, emit)

    def _reuse(self, req: LiveRequest, emit) -> int:
        """Extend `req`'s prefill from the prefix store if a longer prefix is stored. Checked at admission and
        before every chunk, so requests admitted together still reuse what an earlier one computes first.
        Returns tokens emitted (1 if the whole prompt was stored: its first token is the stored boundary token)."""
        if self.store is None or req.tokens:
            return 0
        hit = self.store.lookup(req.prompt_ids, PREFILL_CHUNK)
        if hit is None or hit[1] <= req.prefilled:
            return 0
        src, end, token = hit
        self.backend.copy_prefix(req.cache, src, end)
        self._reused_now += end - req.prefilled
        req.reused += end - req.prefilled
        req.prefilled = end
        if token is None:
            return 0
        self._commit(req, int(token), emit)
        return 1

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.runtime.fwd.device)

    def _serial(self, plan, emit) -> tuple[int, int, float, float]:
        """Phase 3 order: the decodes (concurrently), then the prefill chunks one after another."""
        emitted, paused_now = 0, 0
        t0 = time.perf_counter()
        for req, token in self.backend.decode(plan.decode):
            self._commit(req, token, emit)
            emitted += 1
        decode_ms = (time.perf_counter() - t0) * 1000
        if plan.decode:
            self.costs.observe_decode(len(plan.decode), decode_ms)
        t_prefill = time.perf_counter()

        for req in plan.prefill:
            if req.tokens or req not in self.active:
                continue  # prefill already finished (whole prompt reused, or paused)
            emitted += self._reuse(req, emit)
            if req.tokens:
                continue
            t0 = time.perf_counter()
            token, boundary = self.backend.prefill_chunk(req)
            if self.store is not None:
                self.store.register(req.request_id, req.cache, req.prompt_ids, req.prefilled, boundary)
            if token is not None:
                self._commit(req, token, emit)
                emitted += 1
                if not req.done and self.policy.should_yield(self):
                    self.active.remove(req)
                    self.paused.append(req)
                    paused_now += 1
            else:
                self._sync()  # the final chunk synchronized through int(); time the others honestly
            self.costs.observe_chunk((time.perf_counter() - t0) * 1000)
        prefill_ms = (time.perf_counter() - t_prefill) * 1000
        return emitted, paused_now, decode_ms, prefill_ms

    def _overlapped(self, plan, emit) -> tuple[int, int, float, float]:
        """Prefill concurrency: launch the decodes, then the prefill chunks on the prefill stream, and only then
        wait for tokens, so the chunks run beside the decodes. The step ends when both have finished (no GPU work
        is left running across `step` calls). Same forwards, same kernels: only their order on the GPU changes."""
        emitted, paused_now = 0, 0
        t0 = time.perf_counter()
        pending = self.backend.launch_decodes(plan.decode)
        ps = self.runtime.prefill_stream
        if ps is not None:
            ps.wait_stream(torch.cuda.current_stream())  # admission's KV allocation and prefix copies
        launched = []
        with torch.cuda.stream(ps) if ps is not None else contextlib.nullcontext():
            for req in plan.prefill:
                # skip finished prefill: first token committed, or final chunk already launched in this step
                if req.tokens or req not in self.active or req.prefilled >= len(req.prompt_ids):
                    continue
                emitted += self._reuse(req, emit)  # prefix copies run on the prefill stream, in order
                if req.tokens or req.prefilled >= len(req.prompt_ids):
                    continue
                final, boundary = self.backend.launch_chunk(req)
                if self.store is not None:
                    self.store.register(req.request_id, req.cache, req.prompt_ids, req.prefilled, boundary)
                launched.append((req, final, boundary))
        for req, token in self.backend.read_decodes(pending):
            self._commit(req, token, emit)
            emitted += 1
        decode_ms = (time.perf_counter() - t0) * 1000
        if plan.decode:
            self.costs.observe_decode(len(plan.decode), decode_ms)
        t_prefill = time.perf_counter()
        with torch.cuda.stream(ps) if ps is not None else contextlib.nullcontext():
            for req, final, boundary in launched:
                if not final:
                    continue
                self._commit(req, int(boundary), emit)  # waits for the prefill stream only
                emitted += 1
                if not req.done and self.policy.should_yield(self):
                    self.active.remove(req)
                    self.paused.append(req)
                    paused_now += 1
        self._sync()  # the step ends when the chunks have finished too
        prefill_ms = (time.perf_counter() - t_prefill) * 1000
        if launched:
            self.costs.observe_chunk((time.perf_counter() - t0) * 1000 / len(launched))
        return emitted, paused_now, decode_ms, prefill_ms

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        start = self.counters.now_ms()
        emitted = 0
        paused_now = 0
        self._reused_now = 0
        with torch.inference_mode():
            self.queue.extend(LiveRequest(r, self.runtime.fwd.device) for r in arrivals)
            admit = self.policy.admit(self)
            chosen = {id(r) for r in admit}
            self.queue = [r for r in self.queue if id(r) not in chosen]
            self.paused = [r for r in self.paused if id(r) not in chosen]
            for req in admit:
                emitted += self._admit(req, emit)
            plan = self.policy.work(self)

            admit_ms = self.counters.now_ms() - start
            run = self._overlapped if self.prefill_overlap else self._serial
            emitted_now, paused_now, decode_ms, prefill_ms = run(plan, emit)
            emitted += emitted_now

        t_retire = time.perf_counter()
        for req in [r for r in self.active if r.done]:
            if self.store is not None:
                self.store.retire(req.request_id)  # keep its prompt KV for reuse (bounded LRU)
            self.kv.release(req.request_id)
            req.cache = None
        self.active = [r for r in self.active if not r.done]
        retire_ms = (time.perf_counter() - t_retire) * 1000
        self.counters.record(start_ms=start, duration_ms=self.counters.now_ms() - start, decodes=len(plan.decode),
                             prefill_chunks=len(plan.prefill), admitted=len(admit), queued=len(self.queue),
                             active=len(self.active), emitted=emitted, paused=paused_now,
                             reused_tokens=self._reused_now, paused_total=len(self.paused),
                             retained_mib=self.store.retained_bytes() / 2**20 if self.store is not None else 0.0,
                             admit_ms=admit_ms, decode_ms=decode_ms, prefill_ms=prefill_ms, retire_ms=retire_ms)
        self.step_index += 1
