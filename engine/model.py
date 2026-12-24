"""Our own Qwen2 forward pass over `context.target`'s weights, with a pre-sized KV cache we own.

A single-request forward that reproduces the Hugging Face forward the oracle runs. Per-token arithmetic reuses the
model's own submodules (RMSNorm, projections, rotary embedding, MLP, LM head). This module owns the KV cache, the masks
and the attention calls, which the CUDA graphs (engine/graphs.py) need to control. `KVPool`, `forward_ragged` and the
`last_only` / `all_rows` options of `forward` are used only by the study scripts (batching and graph experiments).

HF (transformers 5.15.1, attn_implementation="sdpa") calls attention in three ways, mirrored by `_attention`:
  1. Chunk with an empty cache: no mask, is_causal=True, enable_gqa=True.
  2. Chunk after earlier tokens: KV heads repeated, explicit boolean causal mask with offset, is_causal=False.
  3. One-token decode: no mask, is_causal=False, enable_gqa=True.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


class KVCache:
    """One request's keys and values, pre-sized to `capacity` tokens. Layout per layer: (1, kv_heads, capacity, head_dim)."""

    def __init__(self, num_layers: int, kv_heads: int, head_dim: int, capacity: int, device, dtype):
        shape = (1, kv_heads, capacity, head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.capacity = capacity
        self.length = 0  # tokens stored

    def clone(self, capacity: int | None = None, length: int | None = None) -> "KVCache":
        """Copy of the first `length` tokens (default: all stored) into a new cache of `capacity` tokens."""
        length = self.length if length is None else length
        if length > self.length:
            raise ValueError("cannot clone more tokens than are stored")
        k0 = self.k[0]
        new = KVCache(len(self.k), k0.shape[1], k0.shape[3], capacity or self.capacity, k0.device, k0.dtype)
        for i in range(len(self.k)):
            new.k[i][:, :, :length] = self.k[i][:, :, :length]
            new.v[i][:, :, :length] = self.v[i][:, :, :length]
        new.length = length
        return new

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write this forward's keys/values after the stored ones and return views of everything up to them."""
        start, end = self.length, self.length + k.shape[2]
        if end > self.capacity:
            raise ValueError(f"KV cache overflow: {end} > {self.capacity}")
        self.k[layer][:, :, start:end] = k
        self.v[layer][:, :, start:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


class KVPool:
    """KV storage for `slots` requests in one tensor per layer: (slots, kv_heads, capacity, head_dim).

    `cache(slot)` returns a KVCache whose tensors are views of that slot, so prefill through QwenForward.forward
    writes straight into the pool, and a CUDA graph can read any slot through a slot index held on the device.
    """

    def __init__(self, num_layers: int, kv_heads: int, head_dim: int, slots: int, capacity: int, device, dtype):
        shape = (slots, kv_heads, capacity, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.slots, self.capacity = slots, capacity

    def cache(self, slot: int) -> KVCache:
        c = KVCache.__new__(KVCache)
        c.k = [k[slot:slot + 1] for k in self.k]
        c.v = [v[slot:slot + 1] for v in self.v]
        c.capacity, c.length = self.capacity, 0
        return c


class QwenForward:
    """Forward passes for one request at a time, numerically mirroring HF's Qwen2ForCausalLM with SDPA."""

    def __init__(self, model):
        cfg = model.config
        if any(t != "full_attention" for t in cfg.layer_types):
            raise ValueError("only full-attention Qwen2 layers are supported")
        self.lm = model
        self.inner = model.model
        self.num_layers = cfg.num_hidden_layers
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype

    def new_cache(self, capacity: int) -> KVCache:
        return KVCache(self.num_layers, self.kv_heads, self.head_dim, capacity, self.device, self.dtype)

    def new_pool(self, slots: int, capacity: int) -> KVPool:
        return KVPool(self.num_layers, self.kv_heads, self.head_dim, slots, capacity, self.device, self.dtype)

    def _attention(self, q, k, v, offset: int) -> torch.Tensor:
        """q: (1, heads, T, d); k, v: (1, kv_heads, offset + T, d). Returns (1, T, heads, d)."""
        t = q.shape[2]
        if t == 1:  # decode
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling, enable_gqa=True)
        elif offset == 0:  # first chunk
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=True)
        else:  # later chunk: query i (absolute position offset + i) sees keys 0 .. offset + i
            q_pos = torch.arange(t, device=q.device) + offset
            kv_pos = torch.arange(offset + t, device=q.device)
            mask = (kv_pos[None, :] <= q_pos[:, None]).view(1, 1, t, offset + t)
            out = F.scaled_dot_product_attention(q, repeat_kv(k, self.groups), repeat_kv(v, self.groups),
                                                 attn_mask=mask, is_causal=False, scale=self.scaling)
        return out.transpose(1, 2).contiguous()

    def _padded_decode_attention(self, q, kvs, pad_to: int | None) -> torch.Tensor:
        """Batched decode attention: q (1, heads, B, d), one (k, v) per request; keys zero-padded to a common length
        and masked. Returns (1, B, heads, d)."""
        b = len(kvs)
        length = pad_to or max(k.shape[2] for k, _ in kvs)
        keys = q.new_zeros(b, self.kv_heads, length, self.head_dim)
        values = torch.zeros_like(keys)
        mask = torch.zeros(b, 1, 1, length, dtype=torch.bool, device=q.device)
        for j, (k, v) in enumerate(kvs):
            n = k.shape[2]
            keys[j, :, :n], values[j, :, :n], mask[j, :, :, :n] = k[0], v[0], True
        qb = q[0].transpose(0, 1).unsqueeze(2)  # (B, heads, 1, d)
        out = F.scaled_dot_product_attention(qb, repeat_kv(keys, self.groups), repeat_kv(values, self.groups),
                                             attn_mask=mask, is_causal=False, scale=self.scaling)
        return out.transpose(1, 2).reshape(1, b, -1, self.head_dim)

    def forward_ragged(self, segments: list[tuple[torch.Tensor, KVCache]], *, head: str = "separate",
                       attn: str = "per_segment", pad_to: int | None = None) -> list[torch.Tensor]:
        """One forward over several requests' tokens (ORCA-style selective batching).

        `segments` is a list of (input_ids 1-D, cache). Embedding, norms, projections and MLP run once over all
        tokens; attention runs per segment with the single-request call forms (`attn="per_segment"`), or, when every
        segment is one decode token, as one padded, masked batch (`attn="padded"`, optionally padded to `pad_to`).
        `head="separate"` runs the LM head on each segment's own rows (as the oracle does); `head="gathered"` runs
        it once on the segments' last rows. Returns each segment's last-position logits.
        """
        lens = [ids.numel() for ids, _ in segments]
        offsets = [cache.length for _, cache in segments]
        bounds = [(sum(lens[:j]), sum(lens[:j + 1])) for j in range(len(lens))]
        total = bounds[-1][1]
        if attn == "padded" and any(n != 1 for n in lens):
            raise ValueError("padded attention is only for decode segments")
        ids = torch.cat([s[0] for s in segments]).unsqueeze(0)
        position_ids = torch.cat([torch.arange(n, device=ids.device) + o for n, o in zip(lens, offsets)]).unsqueeze(0)
        h = self.inner.embed_tokens(ids)
        cos, sin = self.inner.rotary_emb(h, position_ids)

        for i, layer in enumerate(self.inner.layers):
            attn_mod = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            q = attn_mod.q_proj(x).view(1, total, -1, self.head_dim).transpose(1, 2)
            k = attn_mod.k_proj(x).view(1, total, -1, self.head_dim).transpose(1, 2)
            v = attn_mod.v_proj(x).view(1, total, -1, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kvs = [cache.append(i, k[:, :, a:b], v[:, :, a:b]) for (a, b), (_, cache) in zip(bounds, segments)]
            if attn == "padded":
                a_out = self._padded_decode_attention(q, kvs, pad_to)
            else:
                a_out = torch.cat([self._attention(q[:, :, a:b], k_all, v_all, off)
                                   for (a, b), (k_all, v_all), off in zip(bounds, kvs, offsets)], dim=1)
            h = residual + attn_mod.o_proj(a_out.reshape(1, total, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        for (_, cache), n in zip(segments, lens):
            cache.length += n
        h = self.inner.norm(h)
        if head == "separate":
            return [self.lm.lm_head(h[:, a:b])[0, -1] for a, b in bounds]
        if head == "gathered":
            return list(self.lm.lm_head(h[:, [b - 1 for _, b in bounds]])[0])
        raise ValueError(f"unknown head mode {head!r}")

    def forward(self, input_ids: torch.Tensor, cache: KVCache, *, last_only: bool = False,
                all_rows: bool = False) -> torch.Tensor:
        """Run `input_ids` (1-D) after the tokens already in `cache`; return the last position's logits (vocab,).

        `last_only=True` runs the LM head on the last position only instead of every position (as HF does).
        `all_rows=True` returns every position's logits (T, vocab) from the same full-width LM head (studies only)."""
        t = input_ids.numel()
        offset = cache.length
        position_ids = (torch.arange(t, device=input_ids.device) + offset).unsqueeze(0)
        h = self.inner.embed_tokens(input_ids.unsqueeze(0))
        cos, sin = self.inner.rotary_emb(h, position_ids)

        for i, layer in enumerate(self.inner.layers):
            attn = layer.self_attn
            residual = h
            x = layer.input_layernorm(h)
            q = attn.q_proj(x).view(1, t, -1, self.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(1, t, -1, self.head_dim).transpose(1, 2)
            v = attn.v_proj(x).view(1, t, -1, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            a = self._attention(q, k_all, v_all, offset)
            h = residual + attn.o_proj(a.reshape(1, t, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        cache.length = offset + t
        h = self.inner.norm(h)
        if last_only:
            return self.lm.lm_head(h[:, -1:])[0, -1]
        logits = self.lm.lm_head(h)[0]  # full-width LM head, as the oracle computes it
        return logits if all_rows else logits[-1]
