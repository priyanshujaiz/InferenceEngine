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
