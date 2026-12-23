"""Exact execution backend: runs the forwards a step plan asks for, with the oracle's shapes only.

Every forward contains one request: on the T4 every batched or fused shape measured changed the logits' bits
(scripts/numerics_study.py). Prefill chunks of up to 128 tokens run through QwenForward (or, with `prefill_graphs`,
piecewise graphs of the chunk's exact length: the same kernels and shapes), and one-token decodes through a
single-request CUDA graph. The decodes of a step run concurrently, one graph instance and one CUDA stream per request;
their kernels are unchanged, so the results are bit-identical (measured on the T4). Tokens are read back in launch
order, each as soon as its own stream has finished.

Launching and reading are separate (`launch_decodes`, `read_decodes`, `launch_chunk`). The engine's `prefill_overlap`
experiment (off in both variants) uses this to launch the decodes, then a prefill chunk on its own stream, and only
then wait for tokens; each forward still runs its own unchanged kernels. With it off, a step reads the decodes' tokens
first and then runs its prefill chunk.

This module only executes. Which requests decode or prefill, and in what order, is the scheduler's decision.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Protocol

import torch

from engine.model import KVCache
from engine.runner import PREFILL_CHUNK
from engine.runtime import Runtime


class Sequence(Protocol):
    """What the backend needs from a request."""

    prompt: torch.Tensor  # prompt token IDs on the device
    prompt_ids: list[int]  # the same prompt token IDs on the host (read for a whole one-token prompt)
    prefilled: int  # prompt tokens already in the cache
    tokens: list[int]  # committed output tokens
    cache: KVCache


class ExactBackend:
    def __init__(self, runtime: Runtime, prefill_graphs: bool = False):
        self.rt = runtime
        self.fwd = runtime.fwd
        # prefill chunks through piecewise graphs of their exact length (bit-identical to the eager chunk forward)
        self.chunk_graphs = runtime.chunk_graphs() if prefill_graphs else None

    def launch_chunk(self, seq: Sequence) -> tuple[bool, torch.Tensor]:
        """Launch the next prompt chunk of `seq` (up to 128 tokens) on the current stream, without waiting.
        Returns (whether it was the final chunk, the boundary token as a device tensor: argmax of this chunk's
        last-row logits; after the final chunk it is the first output token)."""
        n = seq.prompt.numel()
        if seq.prefilled >= n:
            raise RuntimeError("prefill already finished")
        end = min(seq.prefilled + PREFILL_CHUNK, n)
        g = self.chunk_graphs
        if g is not None and g.supports(end - seq.prefilled):
            logits = g.forward(seq.prompt[seq.prefilled:end], seq.cache)  # static buffer: argmax is queued right after
        else:
            logits = self.fwd.forward(seq.prompt[seq.prefilled:end], seq.cache)
        seq.prefilled = end
        return end == n, torch.argmax(logits)

    def prefill_chunk(self, seq: Sequence) -> tuple[int | None, torch.Tensor]:
        """Run the next prompt chunk of `seq`. Returns (first output token after the final chunk else None, the
        boundary token as a device tensor, for the prefix store)."""
        final, boundary = self.launch_chunk(seq)
        return (int(boundary) if final else None), boundary

    @staticmethod
    def copy_prefix(dst: KVCache, src: KVCache, end: int) -> None:
        """Extend `dst` (holding the first dst.length prompt positions) to `end` positions by copying them from `src`,
        which holds the same prompt prefix (exact prefix reuse)."""
        start = dst.length
        if not start < end <= min(src.length, dst.capacity):
            raise ValueError("invalid prefix copy")
        for i in range(len(dst.k)):
            dst.k[i][:, :, start:end] = src.k[i][:, :, start:end]
            dst.v[i][:, :, start:end] = src.v[i][:, :, start:end]
        dst.length = end

    def decode(self, seqs: list[Sequence]) -> Iterator[tuple[Sequence, int]]:
        """Decode one token for each sequence (feeding its last committed token), concurrently. Yields
        (sequence, token) in the given order, each as soon as that sequence's forward has finished."""
        yield from self.read_decodes(self.launch_decodes(seqs))

    def launch_decodes(self, seqs: list[Sequence]) -> list:
        """Launch one decode per sequence, each on its own stream, without waiting for any of them. A sequence with
        a one-token prompt and nothing computed yet is fed its prompt token (its prefill). Returns
        (sequence, stream, token tensor, logits tensor) per sequence, for `read_decodes`."""
        if len(seqs) > len(self.rt.decoders):
            raise ValueError(f"at most {len(self.rt.decoders)} concurrent decodes")
        cuda = self.rt.cuda
        if cuda:
            current = torch.cuda.current_stream()
        pending = []
        for seq, dec, stream in zip(seqs, self.rt.decoders, self.rt.streams):
            if seq.tokens and seq.prefilled == seq.prompt.numel():
                feed = seq.tokens[-1]
            elif not seq.tokens and seq.prefilled == 0 and seq.prompt.numel() == 1:
                feed = seq.prompt_ids[0]  # a whole one-token prompt: its prefill is a decode at position 0
                seq.prefilled = 1
            else:
                raise RuntimeError("decode before prefill finished")
            ctx = torch.cuda.stream(stream) if cuda else contextlib.nullcontext()
            if cuda:
                stream.wait_stream(current)  # KV written by earlier forwards on the default stream
            with ctx:
                logits = dec.step([feed], [seq.cache])[0]
                pending.append((seq, stream, torch.argmax(logits), logits))
        return pending

    def read_decodes(self, pending: list) -> Iterator[tuple[Sequence, int]]:
        """Read launched decodes' tokens in launch order, each as soon as its own stream has finished."""
        cuda = self.rt.cuda
        if cuda:
            current = torch.cuda.current_stream()
        for seq, stream, token, _ in pending:
            ctx = torch.cuda.stream(stream) if cuda else contextlib.nullcontext()
            with ctx:  # the device-to-host copy waits for this stream only
                value = int(token)
            if cuda:
                current.wait_stream(stream)  # later default-stream work sees this request's KV write
            yield seq, value
