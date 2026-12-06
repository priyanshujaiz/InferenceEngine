"""Our own Qwen2 forward pass over `context.target`'s weights, with a pre-sized KV cache we own.

Step 1 of the numerics work: a single-request forward that reproduces the Hugging Face forward the oracle runs.
Per-token arithmetic reuses the model's own submodules (RMSNorm, projections, rotary embedding, MLP, LM head). This
module owns the KV cache, the masks and the attention calls, which batching and CUDA graphs will need to control.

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

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write this forward's keys/values after the stored ones and return views of everything up to them."""
        start, end = self.length, self.length + k.shape[2]
        if end > self.capacity:
            raise ValueError(f"KV cache overflow: {end} > {self.capacity}")
        self.k[layer][:, :, start:end] = k
        self.v[layer][:, :, start:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]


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

    def forward(self, input_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Run `input_ids` (1-D) after the tokens already in `cache`; return the last position's logits (vocab,)."""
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
        return self.lm.lm_head(h)[0, -1]  # full-width LM head, as the oracle computes it
