"""A tiny, randomly initialized Qwen2 for fast CPU tests of engine and harness logic.

Same architecture class (Qwen2ForCausalLM), the real vocabulary (so real token IDs are valid), and grouped-query
attention like the target, but 2 layers and a small hidden size. Its outputs are meaningless; only use it to test
logic (scheduling, cache bookkeeping, emit contract, metrics). FP16 numerics questions need the real model on a T4.
"""

from __future__ import annotations

from harness.context import Context

EOS_ID = 151643  # Qwen2.5 <|endoftext|>, same as the target
VOCAB_SIZE = 151936  # same as the target


def tiny_context(seed: int = 0, dtype=None, num_layers: int = 2) -> Context:
    """Build a Context around a deterministic tiny Qwen2 on CPU (FP32 by default)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA, like the target (12 query heads / 2 KV heads)
        head_dim=16,
        max_position_embeddings=1024,  # covers 768 prompt + 64 output tokens
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
        bos_token_id=EOS_ID,
        eos_token_id=EOS_ID,
        attn_implementation="sdpa",
    )
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(config).to(dtype or torch.float32).eval()
    model.requires_grad_(False)
    return Context(target=model, device="cpu", eos_id=EOS_ID)
