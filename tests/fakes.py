"""Test doubles."""

from __future__ import annotations

from types import SimpleNamespace

import torch


class ScriptedModel:
    """Stands in for the target: returns preset next-token logits rows, one per completed prefill or decode.

    Each request is identified by its KV cache object. A forward that ends the prompt returns row 0, and each
    later decode returns the next row, so `rows` are "the next-token logits after the prompt and after each
    committed token" as in adapter-canary.json. Prefill chunks that do not finish the prompt return zeros.
    """

    def __init__(self, rows: list[list[float]], prompt_len: int):
        self.rows = torch.tensor(rows, dtype=torch.float32)
        self.prompt_len = prompt_len
        self.seen: dict[int, int] = {}

    def __call__(self, input_ids, past_key_values, use_cache=True):
        key = id(past_key_values)
        n = self.seen.get(key, 0) + input_ids.shape[1]
        self.seen[key] = n
        vocab = self.rows.shape[1]
        logits = torch.zeros(1, input_ids.shape[1], vocab)
        if n >= self.prompt_len:
            logits[0, -1] = self.rows[n - self.prompt_len]
        return SimpleNamespace(logits=logits)
