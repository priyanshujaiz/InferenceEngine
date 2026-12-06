"""Our forward (engine/model.py) against HF's forward through DynamicCache: bit-identical logits on the tiny model."""

import random

import pytest
import torch
from transformers import DynamicCache

from engine.model import QwenForward
from engine.runner import PREFILL_CHUNK
from harness.tiny import tiny_context


def run_both(model, prompt, decodes):
    """Prefill in 128-token chunks, then greedy decodes; yields (hf_logits, our_logits) per forward."""
    ours = QwenForward(model)
    cache = ours.new_cache(len(prompt) + decodes)
    hf_cache = DynamicCache()
    ids = torch.tensor(prompt)
    chunks = [ids[i:i + PREFILL_CHUNK] for i in range(0, len(prompt), PREFILL_CHUNK)]
    with torch.inference_mode():
        for step in range(len(chunks) + decodes):
            x = chunks[step] if step < len(chunks) else torch.tensor([int(hf.argmax())])
            hf = model(input_ids=x.unsqueeze(0), past_key_values=hf_cache, use_cache=True).logits[0, -1]
            yield hf, ours.forward(x, cache)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("prompt_len", [1, 5, 127, 128, 129, 300, 768])
def test_logits_bit_identical_to_hf(dtype, prompt_len):
    model = tiny_context(dtype=dtype).target
    rng = random.Random(prompt_len)
    prompt = [rng.randrange(151_000) for _ in range(prompt_len)]
    for n, (hf, ours) in enumerate(run_both(model, prompt, decodes=6)):
        assert ours.dtype == hf.dtype
        assert torch.equal(ours, hf), f"forward {n}: max |diff| {(ours.float() - hf.float()).abs().max()}"


def test_cache_overflow_raises():
    fwd = QwenForward(tiny_context().target)
    cache = fwd.new_cache(4)
    with torch.inference_mode(), pytest.raises(ValueError, match="overflow"):
        fwd.forward(torch.arange(5), cache)
