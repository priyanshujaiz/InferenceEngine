"""Oracle and shared runner: tie-break, EOS handling, chunking and the synthetic adapter canary."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from engine.oracle import oracle_tokens
from engine.runner import PREFILL_CHUNK, SingleSequence, greedy_token
from harness.tiny import tiny_context
from tests.fakes import ScriptedModel

CANARY = json.loads((Path(__file__).resolve().parents[1] / "adapter-canary.json").read_text())


def test_greedy_tie_goes_to_lowest_id():
    assert greedy_token(torch.tensor([0.0, 4.0, 1.0, 4.0])) == 1
    assert greedy_token(torch.tensor([0.0, 0.0, 0.0], dtype=torch.float16)) == 0
    assert type(greedy_token(torch.tensor([1.0, 2.0]))) is int


def test_adapter_canary():
    """Tie between 2 and 6 picks 2; EOS (0) does not stop generation."""
    req = CANARY["request"]
    model = ScriptedModel(CANARY["next_token_logits"], prompt_len=len(req["prompt_ids"]))
    tokens = oracle_tokens(model, "cpu", req["prompt_ids"], req["output_tokens"])
    assert tokens == CANARY["expected_token_ids"] == [5, 2, 0, 7]


@pytest.mark.parametrize("prompt_len,chunks", [(1, [1]), (128, [128]), (129, [128, 1]), (300, [128, 128, 44]), (768, [128] * 6)])
def test_prefill_chunk_boundaries(prompt_len, chunks):
    seq = SingleSequence(list(range(1, prompt_len + 1)), "cpu")
    sizes = []

    def model(input_ids, past_key_values, use_cache=True):
        sizes.append(input_ids.shape[1])
        return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

    results = [seq.prefill_step(model) for _ in chunks]
    assert sizes == chunks
    assert results[:-1] == [None] * (len(chunks) - 1) and results[-1] is not None
    assert seq.prefill_done and PREFILL_CHUNK == 128


def test_tiny_model_oracle_lengths_and_determinism():
    ctx = tiny_context()
    prompt = list(range(500, 800))
    a = oracle_tokens(ctx.target, "cpu", prompt, 10)
    b = oracle_tokens(ctx.target, "cpu", prompt, 10)
    assert len(a) == 10 and a == b and all(type(t) is int for t in a)
    assert oracle_tokens(ctx.target, "cpu", [7], 1) == oracle_tokens(ctx.target, "cpu", [7], 3)[:1]


def test_oracle_matches_full_sequence_argmax():
    """Greedy continuation through the cache equals re-running the whole sequence each time (FP32 CPU)."""
    model = tiny_context().target
    prompt = list(range(1000, 1200))
    tokens = oracle_tokens(model, "cpu", prompt, 5)
    with torch.inference_mode():
        seq = list(prompt)
        for t in tokens:
            assert int(model(input_ids=torch.tensor([seq])).logits[0, -1].argmax()) == t
            seq.append(t)
