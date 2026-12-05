"""The tiny CPU model must be deterministic and behave like the target API-wise."""

import torch

from harness.tiny import EOS_ID, VOCAB_SIZE, tiny_context


def test_context_shape():
    ctx = tiny_context()
    assert ctx.device == "cpu" and ctx.eos_id == EOS_ID and ctx.max_active == 8
    assert type(ctx.target).__name__ == "Qwen2ForCausalLM"


def test_deterministic_per_seed():
    ids = torch.tensor([[17] * 32])
    with torch.inference_mode():
        a = tiny_context(seed=0).target(input_ids=ids).logits
        b = tiny_context(seed=0).target(input_ids=ids).logits
        c = tiny_context(seed=1).target(input_ids=ids).logits
    assert a.shape == (1, 32, VOCAB_SIZE)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_chunked_prefill_with_cache_matches_full_forward():
    """128-token chunks through the HF KV cache give the same final argmax as one full forward."""
    from transformers import DynamicCache

    model = tiny_context().target
    prompt = torch.arange(1000, 1000 + 300).unsqueeze(0)  # 300 tokens: chunks of 128, 128, 44
    with torch.inference_mode():
        full = model(input_ids=prompt).logits[0, -1]
        cache = DynamicCache()
        for start in range(0, prompt.shape[1], 128):
            out = model(input_ids=prompt[:, start : start + 128], past_key_values=cache, use_cache=True)
        chunked = out.logits[0, -1]
    assert int(full.argmax()) == int(chunked.argmax())
    torch.testing.assert_close(full, chunked, rtol=1e-4, atol=1e-4)
