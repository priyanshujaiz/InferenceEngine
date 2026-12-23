"""The optimized engine: scheduler, KV-cache manager and execution backend behind one `step(arrivals, emit)`.

    step:  queue arrivals → policy.admit → admit (allocate KV, reuse a stored prefix, maybe emit a first token)
           → commit known outputs of repeated prompts (output reuse) → policy.work → decodes, concurrent (emit
           each token as it is ready) and prefill chunks in order
           (register each chunk boundary in the prefix store; emit first tokens; yield if the policy says so)
           → commit outputs of repeats whose source just decoded → retire finished requests → update learned costs
           and counters

    Reuse (`prefix_reuse`, the primary mechanism): KV computed earlier in this replay is copied instead of recomputed
    (chunk-aligned prompt prefixes, whole repeated prompts). With `output_reuse` too, a repeated prompt commits the
    earlier request's output tokens (at most 8 per step, as soon as they exist) and decodes any further tokens from a
    copy of its KV. Off (the ablation), every chunk and every decode is computed.

    Prefill concurrency (`prefill_overlap`, off in both variants): the chunks are launched on their own stream right
    after the decodes, so they run beside them; off, they run after the decodes (the reference order).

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

MAX_COMMITS = 8  # per request per step (adapter rule)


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
        self.decode_from = -1  # first step in which it may decode (the step after its first token)
        self.follow = None  # output reuse: (source's tokens, source's output_tokens, source's cache) while mirroring
        self.commit_step, self.step_commits = -1, 0
        self.chunks_skipped = 0  # prompt chunks whose KV was copied instead of computed
        self.output_reused = 0  # output tokens committed from an earlier identical prompt's output

    @property
    def done(self) -> bool:
        return len(self.tokens) >= self.output_tokens

    @property
    def chunks_left(self) -> int:
        return math.ceil((len(self.prompt_ids) - self.prefilled) / PREFILL_CHUNK)


class Engine:
    def __init__(self, context, policy: TwoClock, prefix_reuse: bool = True, prefix_store_mib: float = 1536.0,
                 prefill_overlap: bool = False, output_reuse: bool = True, chunk_wait: str = "decoding",
                 prefill_graphs: bool = False):
        self.max_active = context.max_active
        self.runtime = get_runtime(context.target, context.max_active)
        self.backend = ExactBackend(self.runtime, prefill_graphs=prefill_graphs)
        self.kv = CacheManager(self.runtime.fwd)
        self.store = PrefixStore(int(prefix_store_mib * 2**20)) if prefix_reuse else None
        self.output_reuse = output_reuse and self.store is not None  # sub-flag of reuse
        self.policy = policy
        self.prefill_overlap = prefill_overlap  # prefill chunks run beside the decodes (off)
        if chunk_wait not in ("always", "decoding", "never"):
            raise ValueError(f"chunk_wait must be always, decoding or never, not {chunk_wait!r}")
        self.chunk_wait = chunk_wait  # when a step waits for its non-final chunk (see _serial)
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
            req.decode_from = self.step_index + 1
        if req.commit_step != self.step_index:
            req.commit_step, req.step_commits = self.step_index, 0
        req.step_commits += 1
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
        before = req.chunks_left
        self._reused_now += end - req.prefilled
        req.reused += end - req.prefilled
        req.prefilled = end
        self._skipped_now += before - req.chunks_left
        req.chunks_skipped += before - req.chunks_left
        if token is None:
            return 0
        self._commit(req, int(token), emit)
        if self.output_reuse:
            req.follow = self.store.lookup_output(req.prompt_ids)  # an earlier identical prompt's output
            if req.follow is None:
                self._register_output(req)
        return 1

    def _register_output(self, req: LiveRequest) -> None:
        """`req` has its first token and decodes the rest itself: later identical prompts may reuse its output."""
        if self.output_reuse:
            self.store.register_output(req.request_id, req.cache, req.prompt_ids, req.tokens, req.output_tokens)

    def _follow(self, emit) -> int:
        """Output reuse: each repeat commits the source's tokens it does not have yet (at most MAX_COMMITS per step).
        Once it has all of them and the source has finished, it copies the source's KV for its fed tokens and decodes
        the rest itself. Returns tokens emitted."""
        emitted = 0
        for req in self.active:
            if req.follow is None:
                continue
            tokens, total, src = req.follow
            while not req.done and len(req.tokens) < len(tokens) and self._commits_now(req) < MAX_COMMITS:
                self._commit(req, tokens[len(req.tokens)], emit)
                req.output_reused += 1
                emitted += 1
            if req.done:
                req.follow = None
            elif len(req.tokens) >= len(tokens) >= total:  # source finished: continue from its KV
                end = len(req.prompt_ids) + len(req.tokens) - 1  # prompt + every output token fed so far
                if end > req.cache.length:
                    self.backend.copy_prefix(req.cache, src, end)
                req.follow = None
                req.decode_from = self.step_index + (self._commits_now(req) >= MAX_COMMITS)
        self._output_reused_now += emitted
        return emitted

    def _commits_now(self, req: LiveRequest) -> int:
        return req.step_commits if req.commit_step == self.step_index else 0

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.runtime.fwd.device)

    def _read(self, pending: list, emit) -> tuple[int, int]:
        """Commit launched decodes' tokens as each is ready. A one-token prompt's first token (no token before it)
        is handled like a final chunk's: registered for reuse, and the policy may yield its slot."""
        boundary = {id(seq): token for seq, _, token, _ in pending if not seq.tokens}
        emitted, paused_now = 0, 0
        for req, token in self.backend.read_decodes(pending):
            first = id(req) in boundary
            self._commit(req, token, emit)
            emitted += 1
            if first:
                if self.store is not None:
                    self.store.register(req.request_id, req.cache, req.prompt_ids, 1, boundary[id(req)])
                self._register_output(req)
                if not req.done and self.policy.should_yield(self):
                    self.active.remove(req)
                    self.paused.append(req)
                    paused_now += 1
        return emitted, paused_now

    def _serial(self, plan, emit) -> tuple[int, int, int, float, float]:
        """Reference order: the decodes (concurrently), then the prefill chunks one after another."""
        emitted, paused_now, chunks_run = 0, 0, 0
        t0 = time.perf_counter()
        emitted_d, paused_d = self._read(self.backend.launch_decodes(plan.decode + plan.first), emit)
        emitted += emitted_d
        paused_now += paused_d
        decode_ms = (time.perf_counter() - t0) * 1000
        if plan.decode or plan.first:
            self.costs.observe_decode(len(plan.decode) + len(plan.first), decode_ms)
        t_prefill = time.perf_counter()

        for req in plan.prefill:
            if req.tokens or req not in self.active:
                continue  # prefill already finished (whole prompt reused, or paused)
            emitted += self._reuse(req, emit)
            if req.tokens:
                continue
            t0 = time.perf_counter()
            token, boundary = self.backend.prefill_chunk(req)
            chunks_run += 1
            if self.store is not None:
                self.store.register(req.request_id, req.cache, req.prompt_ids, req.prefilled, boundary)
            if token is not None:
                self._commit(req, token, emit)
                self._register_output(req)
                emitted += 1
                if not req.done and self.policy.should_yield(self):
                    self.active.remove(req)
                    self.paused.append(req)
                    paused_now += 1
            elif self.policy.budget_ms is not None or self.chunk_wait == "always" or (
                    self.chunk_wait == "decoding" and any(r.tokens for r in self.active)):
                # Wait for a non-final chunk only while other requests are decoding (Pressure gaps ~10 % shorter with
                # the wait on the 4060; on the T4 the three chunk_wait settings were equal within noise) or when the
                # step budget needs honest chunk timing. In a pure prefill phase the step returns while the chunk
                # runs and the next chunk's launches queue behind it, as in the baseline, so the GPU does not idle
                # during each host launch (a lone request's prefill).
                self._sync()
            self.costs.observe_chunk((time.perf_counter() - t0) * 1000)
        prefill_ms = (time.perf_counter() - t_prefill) * 1000
        return emitted, paused_now, chunks_run, decode_ms, prefill_ms

    def _overlapped(self, plan, emit) -> tuple[int, int, int, float, float]:
        """Prefill concurrency: launch the decodes, then the prefill chunks on the prefill stream, and only then
        wait for tokens, so the chunks run beside the decodes. The step ends when both have finished (no GPU work
        is left running across `step` calls). Same forwards, same kernels: only their order on the GPU changes."""
        emitted, paused_now = 0, 0
        t0 = time.perf_counter()
        pending = self.backend.launch_decodes(plan.decode + plan.first)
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
        emitted_d, paused_d = self._read(pending, emit)
        emitted += emitted_d
        paused_now += paused_d
        decode_ms = (time.perf_counter() - t0) * 1000
        if plan.decode or plan.first:
            self.costs.observe_decode(len(plan.decode) + len(plan.first), decode_ms)
        t_prefill = time.perf_counter()
        with torch.cuda.stream(ps) if ps is not None else contextlib.nullcontext():
            for req, final, boundary in launched:
                if not final:
                    continue
                self._commit(req, int(boundary), emit)  # waits for the prefill stream only
                self._register_output(req)
                emitted += 1
                if not req.done and self.policy.should_yield(self):
                    self.active.remove(req)
                    self.paused.append(req)
                    paused_now += 1
        self._sync()  # the step ends when the chunks have finished too
        prefill_ms = (time.perf_counter() - t_prefill) * 1000
        if launched:
            self.costs.observe_chunk((time.perf_counter() - t0) * 1000 / len(launched))
        return emitted, paused_now, len(launched), decode_ms, prefill_ms

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        start = self.counters.now_ms()
        emitted = 0
        paused_now = 0
        self._reused_now = self._skipped_now = self._output_reused_now = 0
        with torch.inference_mode():
            self.queue.extend(LiveRequest(r, self.runtime.fwd.device) for r in arrivals)
            admit = self.policy.admit(self)
            chosen = {id(r) for r in admit}
            self.queue = [r for r in self.queue if id(r) not in chosen]
            self.paused = [r for r in self.paused if id(r) not in chosen]
            for req in admit:
                emitted += self._admit(req, emit)
            emitted += self._follow(emit)
            plan = self.policy.work(self)

            admit_ms = self.counters.now_ms() - start
            run = self._overlapped if self.prefill_overlap else self._serial
            emitted_now, paused_now, chunks_run, decode_ms, prefill_ms = run(plan, emit)
            emitted += emitted_now
            emitted += self._follow(emit)  # sources that decoded in this step

        t_retire = time.perf_counter()
        for req in [r for r in self.active if r.done]:
            if self.store is not None:
                self.store.retire(req.request_id)  # keep its prompt KV for reuse (bounded LRU)
            self.kv.release(req.request_id)
            self.counters.finish_request(req.request_id, prompt=len(req.prompt_ids), reused_tokens=req.reused,
                                         chunks_skipped=req.chunks_skipped, output_reused=req.output_reused,
                                         first_step=req.first_step, last_step=self.step_index)
            req.cache = None
        self.active = [r for r in self.active if not r.done]
        retire_ms = (time.perf_counter() - t_retire) * 1000
        self.counters.record(start_ms=start, duration_ms=self.counters.now_ms() - start, decodes=len(plan.decode),
                             prefill_chunks=chunks_run, admitted=len(admit), queued=len(self.queue),
                             active=len(self.active), emitted=emitted, paused=paused_now,
                             reused_tokens=self._reused_now, chunks_skipped=self._skipped_now,
                             output_reused=self._output_reused_now, one_token_prefills=len(plan.first),
                             paused_total=len(self.paused),
                             retained_mib=self.store.retained_bytes() / 2**20 if self.store is not None else 0.0,
                             admit_ms=admit_ms, decode_ms=decode_ms, prefill_ms=prefill_ms, retire_ms=retire_ms)
        self.step_index += 1
