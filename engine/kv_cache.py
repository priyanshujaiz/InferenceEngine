"""KV-cache ownership for one engine instance.

Every live request (active or paused) owns one KVCache with a fixed capacity of prompt + output tokens, allocated
when it is admitted and released when it completes. The tensors keep the same addresses for the request's whole
lifetime (nothing is ever reallocated or moved), which CUDA graphs and concurrent streams rely on.

Isolation: a CacheManager belongs to one engine, so nothing survives `make_engine`. New caches are zero-filled, so a
request can never observe another request's (or another engine's) KV contents, even through recycled memory.
"""

from __future__ import annotations

import torch

from engine.model import KVCache, QwenForward


class CacheManager:
    def __init__(self, fwd: QwenForward):
        self.fwd = fwd
        self._caches: dict[str, KVCache] = {}

    def allocate(self, request_id: str, capacity: int) -> KVCache:
        if request_id in self._caches:
            raise ValueError(f"KV already allocated for {request_id!r}")
        f = self.fwd
        cache = KVCache.__new__(KVCache)
        shape = (1, f.kv_heads, capacity, f.head_dim)
        cache.k = [torch.zeros(shape, device=f.device, dtype=f.dtype) for _ in range(f.num_layers)]
        cache.v = [torch.zeros(shape, device=f.device, dtype=f.dtype) for _ in range(f.num_layers)]
        cache.capacity, cache.length = capacity, 0
        self._caches[request_id] = cache
        return cache

    def get(self, request_id: str) -> KVCache:
        return self._caches[request_id]

    def release(self, request_id: str) -> None:
        del self._caches[request_id]

    def __len__(self) -> int:
        return len(self._caches)

    def __contains__(self, request_id: str) -> bool:
        return request_id in self._caches

    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for c in self._caches.values() for t in c.k + c.v)


def cache_bytes(cache: KVCache) -> int:
    return sum(t.numel() * t.element_size() for t in cache.k + cache.v)


class PrefixStore:
    """Per-replay index of prompt prefixes whose KV has been computed, for exact prefix reuse.

    A prefix is registered at each chunk boundary of a request's prefill: `end` = 128, 256, … and the prompt length.
    Another request may reuse the first `end` positions only where its own oracle prefill would also end a chunk:
    `end` a multiple of 128 below its prompt length, or `end` equal to its prompt length (then the prompts are equal
    and the stored boundary token is its first output token). The KV of those positions was computed by the same
    chunk sequence as the oracle would compute it, so copying it is bit-identical (verified on the T4).

    Output reuse: a request whose prompt was computed in full also registers its output token list (a live list that
    grows while it decodes) under the whole prompt. A later request with the same prompt commits those tokens without
    any forward, and, if it needs more, continues decoding from a copy of the source's KV (prompt + fed outputs).
    Greedy output depends only on the prompt, and the source's tokens and KV are bit-identical to what the oracle
    computes, so the repeat's output is too.

    Entries point at the source request's own cache, live or completed. Completed requests' caches are retained (LRU,
    bounded by `max_bytes`) so prompts repeated after the original finished are still covered. A new store is
    created for every engine (make_engine), so nothing crosses timed replays.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._entries: dict[tuple, tuple[str, int, object]] = {}  # prefix -> (owner id, end, boundary token tensor)
        self._caches: dict[str, KVCache] = {}  # owner id -> cache (live or retained)
        self._retained: dict[str, int] = {}  # completed owners in LRU order -> bytes
        self._keys: dict[str, list[tuple]] = {}
        self._outputs: dict[tuple, tuple[str, list[int], int]] = {}  # whole prompt -> (owner, tokens, output_tokens)
        self._out_keys: dict[str, tuple] = {}

    def register(self, owner: str, cache: KVCache, prompt_ids: list[int], end: int, token) -> None:
        key = tuple(prompt_ids[:end])
        if key in self._entries:
            return
        self._entries[key] = (owner, end, token)
        self._caches[owner] = cache
        self._keys.setdefault(owner, []).append(key)

    def register_output(self, owner: str, cache: KVCache, prompt_ids: list[int], tokens: list[int],
                        total: int) -> None:
        """`owner` has its first token and will decode the rest itself: its `tokens` list will hold its first `total`
        greedy output tokens, and its cache the KV of the prompt and of every output token it feeds."""
        key = tuple(prompt_ids)
        if key in self._outputs:
            return
        self._outputs[key] = (owner, tokens, total)
        self._out_keys[owner] = key
        self._caches[owner] = cache

    def lookup_output(self, prompt_ids: list[int]) -> tuple[list[int], int, KVCache] | None:
        """(source's output tokens so far, its output_tokens, its cache) for an identical earlier prompt."""
        hit = self._outputs.get(tuple(prompt_ids))
        if hit is None:
            return None
        owner, tokens, total = hit
        if owner in self._retained:
            self._retained[owner] = self._retained.pop(owner)
        return tokens, total, self._caches[owner]

    def lookup(self, prompt_ids: list[int], chunk: int) -> tuple[KVCache, int, object] | None:
        """Longest reusable prefix for this prompt: (source cache, end, boundary token or None)."""
        n = len(prompt_ids)
        for end in [n] + list(range((n - 1) // chunk * chunk, 0, -chunk)):
            hit = self._entries.get(tuple(prompt_ids[:end]))
            if hit is not None:
                owner, _, token = hit
                if owner in self._retained:  # touch for LRU
                    self._retained[owner] = self._retained.pop(owner)
                return self._caches[owner], end, token if end == n else None
        return None

    def retire(self, owner: str) -> None:
        """The owner completed: keep its cache for reuse (LRU-bounded) or drop it if it registered nothing."""
        if owner not in self._caches:
            return
        self._retained[owner] = cache_bytes(self._caches[owner])
        while self._retained and sum(self._retained.values()) > self.max_bytes:
            self._drop(next(iter(self._retained)))

    def _drop(self, owner: str) -> None:
        for key in self._keys.pop(owner, []):
            del self._entries[key]
        if owner in self._out_keys:
            del self._outputs[self._out_keys.pop(owner)]
        del self._caches[owner]
        self._retained.pop(owner, None)

    def retained_bytes(self) -> int:
        return sum(self._retained.values())

    def __len__(self) -> int:
        return len(self._entries)
