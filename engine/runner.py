"""Single-request forward passes shared by the oracle and the baseline.

Both reference implementations go through this module so they run exactly the same arithmetic: one request per
forward, prefill in chunks of PREFILL_CHUNK tokens through that request's own KV cache, then one-token decodes.
"""

from __future__ import annotations

import torch

PREFILL_CHUNK = 128


def greedy_token(logits_row: torch.Tensor) -> int:
    """Argmax of one row of logits; ties go to the lowest token ID (torch.argmax returns the first maximum)."""
    return int(torch.argmax(logits_row))


class SingleSequence:
    """One request's progress through the model: prompt position and private KV cache."""

    def __init__(self, prompt_ids: list[int], device: str, chunk: int = PREFILL_CHUNK):
        from transformers import DynamicCache

        if not prompt_ids:
            raise ValueError("prompt_ids must be nonempty")
        self.prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        self.device = device
        self.chunk = chunk
        self.prefilled = 0  # prompt tokens already in the cache
        self.cache = DynamicCache()

    @property
    def prefill_done(self) -> bool:
        return self.prefilled == self.prompt.numel()

    def _forward(self, model, input_ids: torch.Tensor) -> torch.Tensor:
        out = model(input_ids=input_ids.unsqueeze(0), past_key_values=self.cache, use_cache=True)
        return out.logits[0, -1]

    def prefill_step(self, model) -> int | None:
        """Run the next prefill chunk. Returns the first output token after the final chunk, else None."""
        if self.prefill_done:
            raise RuntimeError("prefill already finished")
        end = min(self.prefilled + self.chunk, self.prompt.numel())
        logits = self._forward(model, self.prompt[self.prefilled : end])
        self.prefilled = end
        return greedy_token(logits) if self.prefill_done else None

    def decode_step(self, model, last_token: int) -> int:
        """Feed the last committed token and return the next one."""
        if not self.prefill_done:
            raise RuntimeError("decode before prefill finished")
        ids = torch.tensor([last_token], dtype=torch.long, device=self.device)
        return greedy_token(self._forward(model, ids))
