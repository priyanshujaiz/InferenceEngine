"""Per-process execution resources that may outlive one engine: compiled code, never request state.

The participant brief allows keeping immutable weights and compiled code in the worker process. CUDA graph capture
is slow enough to belong in warmup, so the first `make_engine` for a model builds a Runtime and later calls reuse it:

- one QwenForward (holds no state of its own);
- `max_active` single-request graph decoders (`GraphedDecode`, batch 1), so every concurrently decoding request
  gets its own graph instance and static buffers;
- one CUDA stream per decoder, and one prefill stream (used only by the `prefill_overlap` experiment, off);
- when the first engine with `prefill_graphs` is built (`chunk_graphs()`, during warmup), piecewise graphs for
  prefill chunks of every length 1..128 (GraphedChunk).

The decoders' and chunk graphs' static buffers carry activations of the last forward they ran. They are always
overwritten before being read, and `reset()` (called by every `make_engine`) also zero-fills them, so no mutable
execution state is carried from one engine instance to the next. KV caches are not part of the runtime; each engine owns its own.
"""

from __future__ import annotations

import torch

from engine.graphs import GraphedChunk, GraphedDecode
from engine.model import QwenForward

_RUNTIMES: dict[int, "Runtime"] = {}


class Runtime:
    def __init__(self, model, max_active: int):
        self.model = model
        self.fwd = QwenForward(model)
        self.cuda = self.fwd.device.type == "cuda"
        with torch.inference_mode():
            self.decoders = [GraphedDecode(self.fwd, 1) for _ in range(max_active)]
        self.streams = [torch.cuda.Stream(device=self.fwd.device) for _ in range(max_active)] if self.cuda \
            else [None] * max_active
        self.prefill_stream = torch.cuda.Stream(device=self.fwd.device) if self.cuda else None
        self._chunk_graphs: GraphedChunk | None = None

    def chunk_graphs(self) -> GraphedChunk:
        """Prefill-chunk graphs, captured on first use (during warmup: the first make_engine that enables them)."""
        if self._chunk_graphs is None:
            with torch.inference_mode():
                self._chunk_graphs = GraphedChunk(self.fwd)
        return self._chunk_graphs

    def reset(self) -> None:
        """Zero every mutable buffer the decoders and the chunk graphs hold (inputs, activations and attention
        outputs; graph outputs are recomputed from these on every replay)."""
        if self.cuda:
            torch.cuda.synchronize(self.fwd.device)
        with torch.inference_mode():
            for d in self.decoders:
                d.ids.zero_()
                d.pos.zero_()
                for buf in d.attn_out:
                    buf.zero_()
            c = self._chunk_graphs
            if c is not None:
                for buf in (c.ids, c.pos, c.h, c.cos, c.sin, c.q, c.k, c.v, c.attn_out, c.logits):
                    if buf is not None:
                        buf.zero_()


def get_runtime(model, max_active: int) -> Runtime:
    """The process-wide runtime for `model`, created on first use (graph capture happens here, during warmup)."""
    rt = _RUNTIMES.get(id(model))
    if rt is None or rt.model is not model or len(rt.decoders) < max_active:
        rt = Runtime(model, max_active)
        _RUNTIMES[id(model)] = rt
    rt.reset()
    return rt
