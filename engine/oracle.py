"""Reference outputs: each request alone, 128-token prefill chunks, one-token greedy decodes.

EOS is an ordinary token; every request produces exactly `output_tokens` tokens.
"""

from __future__ import annotations

import torch

from engine.runner import SingleSequence


def oracle_tokens(model, device: str, prompt_ids: list[int], output_tokens: int) -> list[int]:
    if output_tokens < 1:
        raise ValueError("output_tokens must be at least 1")
    seq = SingleSequence(prompt_ids, device)
    with torch.inference_mode():
        token = None
        while token is None:
            token = seq.prefill_step(model)
        tokens = [token]
        while len(tokens) < output_tokens:
            tokens.append(seq.decode_step(model, tokens[-1]))
    return tokens


def oracle_for_requests(model, device: str, requests: list[dict]) -> dict[str, list[int]]:
    """Oracle outputs keyed by request ID."""
    return {
        r["request_id"]: oracle_tokens(model, device, r["prompt_ids"], r["output_tokens"]) for r in requests
    }
