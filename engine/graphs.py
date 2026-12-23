"""CUDA graphs for the engine's forwards: piecewise graphs for decodes (GraphedDecode) and for prefill chunks of every
exact length (GraphedChunk), plus a full-step decode graph per KV length measured by the studies (FullGraphDecode, not
used by the engine).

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


class GraphedChunk:
    """Piecewise CUDA graphs for one request's prefill chunk of exactly T tokens, one set per T in `lengths`.

    Same pieces as GraphedDecode (everything between two attention calls is one graph), but over a chunk of T tokens
    of one request: positions offset .. offset + T - 1, the oracle's chunk attention form (causal for the first chunk,
    explicit offset mask after it) run eagerly between pieces through QwenForward._attention, and the full-width LM
    head over all T rows (as the oracle computes it), keeping the last row's logits. No padding: each T has its own
    graphs, so every matrix keeps the oracle's shape.

    Memory: all lengths share one set of static buffers sized for the largest T (pieces copy their outputs into views
    of them; copies are exact) and one graph memory pool, so only one piece's intermediates are ever resident. Only
    one chunk may run at a time (the engine runs chunks one after another on one stream).
    """

    def __init__(self, fwd: QwenForward, lengths=range(1, 129), use_graphs: bool | None = None):
        self.f = fwd
        self.layers = fwd.num_layers
        self.lengths = sorted(set(lengths))
        dev, dt, d = fwd.device, fwd.dtype, fwd.head_dim
        self.use_graphs = (dev.type == "cuda") if use_graphs is None else use_graphs
        n = max(self.lengths)
        heads, kvh = fwd.groups * fwd.kv_heads, fwd.kv_heads
        hidden = fwd.inner.embed_tokens.weight.shape[1]
        self.ids = torch.zeros(1, n, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, n, dtype=torch.long, device=dev)
        self.arange = torch.arange(n, dtype=torch.long, device=dev)
        self.h = torch.zeros(1, n, hidden, dtype=dt, device=dev)
        self.cos = self.sin = None  # (1, n, d) buffers, allocated on first piece 0 (dtype from the rotary module)
        self.q = torch.zeros(1, n, heads, d, dtype=dt, device=dev)  # stored token-major, used as (1, heads, T, d)
        self.k = torch.zeros(1, n, kvh, d, dtype=dt, device=dev)
        self.v = torch.zeros(1, n, kvh, d, dtype=dt, device=dev)
        self.attn_out = torch.zeros(1, n, heads * d, dtype=dt, device=dev)
        self.logits = torch.zeros(fwd.lm.lm_head.weight.shape[0], dtype=dt, device=dev)
        self.graphs: dict[int, list] = {}
        if self.use_graphs:
            self._capture()

    def _piece(self, i: int, t: int) -> None:
        inner, d = self.f.inner, self.f.head_dim
        if i == 0:
            h = inner.embed_tokens(self.ids[:, :t])
            cos, sin = inner.rotary_emb(h, self.pos[:, :t])
            if self.cos is None:
                n = self.h.shape[1]
                self.cos = cos.new_zeros(1, n, cos.shape[-1])
                self.sin = sin.new_zeros(1, n, sin.shape[-1])
            self.cos[:, :t].copy_(cos)
            self.sin[:, :t].copy_(sin)
        else:
            prev = inner.layers[i - 1]
            h = self.h[:, :t] + prev.self_attn.o_proj(self.attn_out[:, :t])
            h = h + prev.mlp(prev.post_attention_layernorm(h))
        if i == self.layers:
            h = inner.norm(h)
            self.logits.copy_(self.f.lm.lm_head(h)[0, -1])
            return
        self.h[:, :t].copy_(h)
        attn = inner.layers[i].self_attn
        x = inner.layers[i].input_layernorm(h)
        q = attn.q_proj(x).view(1, t, -1, d).transpose(1, 2)
        k = attn.k_proj(x).view(1, t, -1, d).transpose(1, 2)
        v = attn.v_proj(x).view(1, t, -1, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, self.cos[:, :t], self.sin[:, :t])
        self.q[:, :t].transpose(1, 2).copy_(q)
        self.k[:, :t].transpose(1, 2).copy_(k)
        self.v[:, :t].transpose(1, 2).copy_(v)

    def _capture(self) -> None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels and cuBLAS handles outside capture
            for t in (self.lengths[0], self.lengths[-1]):
                for i in range(self.layers + 1):
                    self._piece(i, t)
        torch.cuda.current_stream().wait_stream(side)
        pool = torch.cuda.graph_pool_handle()
        for t in self.lengths:
            graphs = []
            for i in range(self.layers + 1):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self._piece(i, t)
                graphs.append(g)
            self.graphs[t] = graphs

    def supports(self, t: int) -> bool:
        return t in self.graphs if self.use_graphs else t in self.lengths

    def forward(self, input_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Run `input_ids` (1-D, T tokens) after the tokens in `cache` on the current stream; return the last
        position's logits (a static buffer, valid until the next call). Same arithmetic as QwenForward.forward."""
        t = input_ids.numel()
        offset = cache.length
        self.ids[:, :t].copy_(input_ids)
        torch.add(self.arange[:t], offset, out=self.pos[0, :t])
        for i in range(self.layers + 1):
            if self.use_graphs:
                self.graphs[t][i].replay()
            else:
                self._piece(i, t)
            if i == self.layers:
                break
            k_all, v_all = cache.append(i, self.k[:, :t].transpose(1, 2), self.v[:, :t].transpose(1, 2))
            a = self.f._attention(self.q[:, :t].transpose(1, 2), k_all, v_all, offset)
            self.attn_out[:, :t].copy_(a.reshape(1, t, -1))
        cache.length = offset + t
        return self.logits
