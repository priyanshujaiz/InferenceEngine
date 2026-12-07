"""Piecewise CUDA graphs for a decode step of a fixed number of requests.

Attention over a variable-length KV cache cannot be captured in a CUDA graph without changing its kernel (padding
plus a mask). So, as in vLLM's piecewise graphs, everything *between* two attention calls is one captured graph:

    piece 0      embedding, rotary tables, layer 0 norm + QKV projections + RoPE
    piece i      layer i-1 output projection + residual + MLP, then layer i norm + QKV + RoPE   (i = 1..L-1)
    piece L      layer L-1 output projection + residual + MLP, final norm, LM head per request

Attention runs eagerly between pieces with the single-request decode call (bit-identical to the oracle's), writing
its output into a static buffer the next piece reads. Without CUDA (`use_graphs=False`) the same pieces run eagerly,
which lets the logic be tested on CPU.
"""

from __future__ import annotations

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from engine.model import KVCache, QwenForward


class GraphedDecode:
    """Decode one token for each of exactly `batch` requests per call."""

    def __init__(self, fwd: QwenForward, batch: int, use_graphs: bool | None = None):
        self.f = fwd
        self.batch = batch
        self.layers = fwd.num_layers
        dev = fwd.device
        self.use_graphs = (dev.type == "cuda") if use_graphs is None else use_graphs
        heads = fwd.groups * fwd.kv_heads
        self.ids = torch.zeros(1, batch, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, batch, dtype=torch.long, device=dev)
        self.attn_out = [torch.zeros(1, batch, heads * fwd.head_dim, dtype=fwd.dtype, device=dev)
                         for _ in range(self.layers)]
        self.out: list[tuple] = [()] * (self.layers + 1)
        self.graphs: list[torch.cuda.CUDAGraph] = []
        if self.use_graphs:
            self._capture()

    def _piece(self, i: int) -> tuple:
        inner, b, d = self.f.inner, self.batch, self.f.head_dim
        if i == 0:
            h = inner.embed_tokens(self.ids)
            cos, sin = inner.rotary_emb(h, self.pos)
        else:
            h, cos, sin = self.out[i - 1][:3]
            prev = inner.layers[i - 1]
            h = h + prev.self_attn.o_proj(self.attn_out[i - 1])
            h = h + prev.mlp(prev.post_attention_layernorm(h))
        if i == self.layers:
            h = inner.norm(h)
            return h, cos, sin, [self.f.lm.lm_head(h[:, j:j + 1])[0, -1] for j in range(b)]
        attn = inner.layers[i].self_attn
        x = inner.layers[i].input_layernorm(h)
        q = attn.q_proj(x).view(1, b, -1, d).transpose(1, 2)
        k = attn.k_proj(x).view(1, b, -1, d).transpose(1, 2)
        v = attn.v_proj(x).view(1, b, -1, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return h, cos, sin, q, k, v

    def _capture(self) -> None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels and cuBLAS handles outside capture
            for _ in range(2):
                for i in range(self.layers + 1):
                    self.out[i] = self._piece(i)
        torch.cuda.current_stream().wait_stream(side)
        pool = torch.cuda.graph_pool_handle()
        for i in range(self.layers + 1):  # captured in replay order, sharing one memory pool
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self.out[i] = self._piece(i)
            self.graphs.append(g)

    def _run(self, i: int) -> None:
        if self.use_graphs:
            self.graphs[i].replay()
        else:
            self.out[i] = self._piece(i)

    def step(self, tokens: list[int], caches: list[KVCache]) -> list[torch.Tensor]:
        """Feed one token per request (cache positions taken from each cache); return each request's logits."""
        if len(tokens) != self.batch or len(caches) != self.batch:
            raise ValueError(f"expected {self.batch} requests")
        # fill_ with host scalars is a kernel launch; a pageable host-to-device copy could block the host and
        # serialize work issued to several CUDA streams
        for j, (tok, cache) in enumerate(zip(tokens, caches)):
            self.ids[0, j].fill_(tok)
            self.pos[0, j].fill_(cache.length)
        for i in range(self.layers + 1):
            self._run(i)
            if i == self.layers:
                break
            q, k, v = self.out[i][3:]
            for j, cache in enumerate(caches):
                k_all, v_all = cache.append(i, k[:, :, j:j + 1], v[:, :, j:j + 1])
                o = self.f._attention(q[:, :, j:j + 1], k_all, v_all, cache.length)
                self.attn_out[i][:, j] = o.reshape(1, -1)
        for cache in caches:
            cache.length += 1
        return [logits.clone() for logits in self.out[self.layers][3]]


class FullGraphDecode:
    """Single-request decode as one CUDA graph per KV length, attention included.

    A graph fixes shapes and memory addresses, so: KV lives in a KVPool (one tensor per layer, one slot per
    request), the slot index, token and position are device tensors filled before replay, and there is one graph
    per KV length L (the number of tokens already cached). Inside the graph each layer writes the new key/value at
    position L of the slot, copies the slot's first L + 1 keys/values out of the pool (a contiguous tensor, the
    layout HF's DynamicCache uses) and runs the oracle's decode attention call on them.

    Graphs depend only on the weights and the pool's addresses, not on any request, so they are captured once
    during warmup. Without CUDA (`use_graphs=False`) the same body runs eagerly for CPU tests.
    """

    def __init__(self, fwd: QwenForward, pool, lengths=None, use_graphs: bool | None = None, progress=None):
        self.f, self.pool = fwd, pool
        dev = fwd.device
        self.use_graphs = (dev.type == "cuda") if use_graphs is None else use_graphs
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.slot = torch.zeros(1, dtype=torch.long, device=dev)
        self.logits = torch.zeros(fwd.lm.lm_head.weight.shape[0], dtype=fwd.dtype, device=dev)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        if self.use_graphs:
            self._capture(list(lengths if lengths is not None else range(1, pool.capacity)), progress)

    def _body(self, length: int) -> None:
        f, inner, d = self.f, self.f.inner, self.f.head_dim
        h = inner.embed_tokens(self.ids)
        cos, sin = inner.rotary_emb(h, self.pos)
        for i, layer in enumerate(inner.layers):
            attn = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            q = attn.q_proj(x).view(1, 1, -1, d).transpose(1, 2)
            k = attn.k_proj(x).view(1, 1, -1, d).transpose(1, 2)
            v = attn.v_proj(x).view(1, 1, -1, d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kp, vp = self.pool.k[i], self.pool.v[i]
            kp[:, :, length].index_copy_(0, self.slot, k[:, :, 0])
            vp[:, :, length].index_copy_(0, self.slot, v[:, :, 0])
            k_all = kp[:, :, :length + 1].index_select(0, self.slot)
            v_all = vp[:, :, :length + 1].index_select(0, self.slot)
            a = f._attention(q, k_all, v_all, length)
            h = residual + attn.o_proj(a.reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = inner.norm(h)
        self.logits.copy_(f.lm.lm_head(h)[0, -1])

    def _capture(self, lengths: list[int], progress) -> None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels outside capture (writes junk into slot 0 only)
            for length in lengths[:2]:
                self._body(length)
        torch.cuda.current_stream().wait_stream(side)
        mem = torch.cuda.graph_pool_handle()
        for n, length in enumerate(lengths):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=mem):
                self._body(length)
            self.graphs[length] = g
            if progress and (n + 1) % progress == 0:
                print(f"  captured {n + 1}/{len(lengths)} graphs", flush=True)

    def step(self, token: int, slot: int, cache: KVCache) -> torch.Tensor:
        """Decode `token` for the request in pool slot `slot` (whose view is `cache`); returns the logits buffer,
        valid until the next call."""
        length = cache.length
        if length + 1 > cache.capacity:
            raise ValueError("KV cache overflow")
        self.ids.fill_(token)
        self.pos.fill_(length)
        self.slot.fill_(slot)
        if self.use_graphs:
            self.graphs[length].replay()
        else:
            self._body(length)
        cache.length = length + 1
        return self.logits
