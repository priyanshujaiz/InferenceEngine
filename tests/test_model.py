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


# ---- batched forms (engine/model.py forward_ragged, engine/graphs.py) --------------------------------------------
# On CPU these check the logic: single-request shapes must stay bit-identical, batched shapes must agree closely.
# Whether batched shapes are bit-identical on the T4 is what scripts/numerics_study.py measures.

from engine.graphs import GraphedDecode  # noqa: E402


def prefilled(fwd, prompts, extra=8):
    caches = []
    for p in prompts:
        c = fwd.new_cache(len(p) + extra)
        for i in range(0, len(p), PREFILL_CHUNK):
            fwd.forward(torch.tensor(p[i:i + PREFILL_CHUNK]), c)
        caches.append(c)
    return caches


PROMPTS = [[(7 * i + 3 * n) % 150_000 for i in range(n)] for n in (1, 130, 257, 64)]


def test_ragged_single_segment_is_bit_identical():
    fwd = QwenForward(tiny_context(dtype=torch.float16).target)
    with torch.inference_mode():
        a, b = prefilled(fwd, [PROMPTS[2]] * 2)
        for tok in (5, 9, 151_000):
            x = torch.tensor([tok])
            assert torch.equal(fwd.forward(x, a), fwd.forward_ragged([(x, b)])[0])
        assert a.length == b.length


@pytest.mark.parametrize("kwargs", [dict(head="separate"), dict(head="gathered"), dict(attn="padded"),
                                    dict(attn="padded", pad_to=300)])
def test_batched_decode_matches_single(kwargs):
    fwd = QwenForward(tiny_context().target)
    with torch.inference_mode():
        ref, var = prefilled(fwd, PROMPTS), prefilled(fwd, PROMPTS)
        toks = [11, 22, 33, 44]
        expected = [fwd.forward(torch.tensor([t]), c) for t, c in zip(toks, ref)]
        got = fwd.forward_ragged([(torch.tensor([t]), c) for t, c in zip(toks, var)], **kwargs)
    for e, g in zip(expected, got):
        torch.testing.assert_close(g, e, rtol=1e-5, atol=1e-5)
        assert int(e.argmax()) == int(g.argmax())
    assert [c.length for c in var] == [c.length for c in ref]


def test_fused_chunk_and_decodes_match_single():
    fwd = QwenForward(tiny_context().target)
    long = list(range(1000, 1300))
    with torch.inference_mode():
        ref, var = prefilled(fwd, PROMPTS[:2]), prefilled(fwd, PROMPTS[:2])
        p_ref, p_var = fwd.new_cache(300), fwd.new_cache(300)
        for i in range(0, 300, PREFILL_CHUNK):
            chunk = torch.tensor(long[i:i + PREFILL_CHUNK])
            expected = [fwd.forward(chunk, p_ref)] + [fwd.forward(torch.tensor([5]), c) for c in ref]
            got = fwd.forward_ragged([(chunk, p_var)] + [(torch.tensor([5]), c) for c in var])
            for e, g in zip(expected, got):
                torch.testing.assert_close(g, e, rtol=1e-5, atol=1e-5)
    assert p_var.length == 300


@pytest.mark.parametrize("batch", [1, 3])
def test_graphed_decode_logic_on_cpu(batch):
    fwd = QwenForward(tiny_context(dtype=torch.float16).target)
    dec = GraphedDecode(fwd, batch, use_graphs=False)
    with torch.inference_mode():
        ref, var = prefilled(fwd, PROMPTS[:batch]), prefilled(fwd, PROMPTS[:batch])
        for toks in ([3, 4, 5][:batch], [6, 7, 8][:batch]):
            expected = [fwd.forward(torch.tensor([t]), c) for t, c in zip(toks, ref)]
            got = dec.step(toks, var)
            for e, g in zip(expected, got):
                if batch == 1:
                    assert torch.equal(e, g)
                torch.testing.assert_close(g, e, rtol=1e-2, atol=1e-2)
    assert [c.length for c in var] == [c.length for c in ref]


def test_cache_clone_and_last_only_head():
    fwd = QwenForward(tiny_context().target)
    with torch.inference_mode():
        (c,) = prefilled(fwd, [PROMPTS[2]])
        d = c.clone(capacity=400, length=128)
        assert d.length == 128 and d.capacity == 400 and torch.equal(d.k[1][:, :, :128], c.k[1][:, :, :128])
        chunk = torch.tensor(PROMPTS[2][128:256])
        e = c.clone(length=128)
        torch.testing.assert_close(fwd.forward(chunk, d, last_only=True), fwd.forward(chunk, e), rtol=1e-5, atol=1e-5)


def test_full_graph_decode_body_matches_forward_on_cpu():
    """FullGraphDecode's body (run eagerly) against the verified forward, through pool slots."""
    from engine.graphs import FullGraphDecode

    fwd = QwenForward(tiny_context(dtype=torch.float16).target)
    pool = fwd.new_pool(slots=3, capacity=300)
    dec = FullGraphDecode(fwd, pool, use_graphs=False)
    with torch.inference_mode():
        for slot, prompt in enumerate(PROMPTS[:3]):
            (ref,) = prefilled(fwd, [prompt])
            cache = pool.cache(slot)
            for i in range(0, len(prompt), PREFILL_CHUNK):
                fwd.forward(torch.tensor(prompt[i:i + PREFILL_CHUNK]), cache)
            for tok in (5, 77, 1234):
                expected = fwd.forward(torch.tensor([tok]), ref)
                assert torch.equal(dec.step(tok, slot, cache), expected)
            assert cache.length == ref.length
        assert torch.equal(pool.k[1][2:3, :, :cache.length], cache.k[1][:, :, :cache.length])  # last slot used


def test_graphed_chunk_pieces_match_forward_on_cpu():
    """GraphedChunk's pieces (run eagerly) against the verified forward: every chunk of several prompts (first chunks,
    later chunks with the offset mask, short final chunks), logits and KV bit-identical, shared buffers reused."""
    from engine.graphs import GraphedChunk

    fwd = QwenForward(tiny_context(dtype=torch.float16).target)
    chunks = GraphedChunk(fwd, use_graphs=False)
    with torch.inference_mode():
        for prompt in PROMPTS + [list(range(500, 900))]:
            ref, var = fwd.new_cache(len(prompt) + 2), fwd.new_cache(len(prompt) + 2)
            for i in range(0, len(prompt), PREFILL_CHUNK):
                x = torch.tensor(prompt[i:i + PREFILL_CHUNK])
                assert chunks.supports(x.numel())
                assert torch.equal(chunks.forward(x, var), fwd.forward(x, ref))
            assert var.length == ref.length == len(prompt)
            for layer in (0, len(ref.k) - 1):
                assert torch.equal(var.k[layer][:, :, :ref.length], ref.k[layer][:, :, :ref.length])
                assert torch.equal(var.v[layer][:, :, :ref.length], ref.v[layer][:, :, :ref.length])
