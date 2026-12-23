"""One-token prompts through the graph decoders (Phase 5, step 3): exactness and timing.

Exactness: for many token IDs, a one-token prompt's prefill as the engine's eager chunk forward (QwenForward.forward,
empty cache) vs as a graph decode at position 0 (the fast path): logits, the KV written at position 0, and the next
decode step's logits must all be bit-identical.
Timing: 8 one-token prompts as 8 eager prefill forwards one after another (the reference order: one chunk per step)
vs launched concurrently on the 8 graph decoders, as the engine does.

    python -m scripts.one_token_study [--ids 300] [--rounds 15] [--out results/runs/one_token_study.json]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.backend import ExactBackend
from engine.kv_cache import CacheManager
from engine.runtime import get_runtime


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out", default="results/runs/one_token_study.json")
    args = ap.parse_args()

    from harness.context import environment, load_context
    ctx = load_context()
    rt = get_runtime(ctx.target, ctx.max_active)
    fwd, backend = rt.fwd, ExactBackend(rt)
    kv = CacheManager(fwd)
    rng = random.Random(0)
    ordinary = ctx.eos_id  # ordinary token IDs are 0 .. eos_id - 1; special IDs above EOS are not sampled
    ids = [0, 1, 17, 21, ordinary - 1, ctx.eos_id] + [rng.randrange(ordinary) for _ in range(args.ids - 6)]

    def seq(tok: int, name: str):
        cache = kv.allocate(name, 2)
        return SimpleNamespace(prompt=torch.tensor([tok], device=fwd.device), prompt_ids=[tok], prefilled=0,
                               tokens=[], cache=cache)

    mismatches = {"logits": 0, "kv": 0, "next_logits": 0}
    with torch.inference_mode():
        for n, tok in enumerate(ids):
            eager, graph = seq(tok, f"e{n}"), seq(tok, f"g{n}")
            le = fwd.forward(eager.prompt, eager.cache).clone()
            eager.prefilled = 1
            pending = backend.launch_decodes([graph])
            list(backend.read_decodes(pending))  # waits for the decoder's stream before the logits are read
            lg = pending[0][3].clone()
            mismatches["logits"] += not torch.equal(le, lg)
            mismatches["kv"] += not all(torch.equal(a[:, :, :1], b[:, :, :1]) for a, b in
                                        zip(eager.cache.k + eager.cache.v, graph.cache.k + graph.cache.v))
            first = int(torch.argmax(le))
            eager.tokens, graph.tokens = [first], [first]
            ne = rt.decoders[0].step([first], [eager.cache])[0].clone()
            ng = rt.decoders[1].step([first], [graph.cache])[0].clone()
            mismatches["next_logits"] += not torch.equal(ne, ng)
            kv.release(f"e{n}")
            kv.release(f"g{n}")

        def eight(mode: str) -> tuple[float, float]:
            seqs = [seq(ids[j], f"t{j}") for j in range(8)]
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            t = time.perf_counter()
            if mode == "eager serial":
                for s in seqs:  # one prefill forward per request, each first token read before the next
                    int(torch.argmax(fwd.forward(s.prompt, s.cache)))
            else:
                list(backend.decode(seqs))
            e1.record()
            torch.cuda.synchronize()
            host = (time.perf_counter() - t) * 1000
            for j in range(8):
                kv.release(f"t{j}")
            return host, e0.elapsed_time(e1)

        timing = {m: [] for m in ("eager serial", "graphs concurrent")}
        for r in range(args.rounds + 2):
            for m in (timing if r % 2 == 0 else list(timing)[::-1]):
                h, g = eight(m)
                if r >= 2:
                    timing[m].append((h, g))
    res = {"environment": environment(), "token_ids_checked": len(ids), "mismatches": mismatches,
           "timing_ms": {m: {"host_median": statistics.median(h for h, _ in v),
                             "gpu_median": statistics.median(g for _, g in v)} for m, v in timing.items()}}
    print(f"token IDs checked: {len(ids)}; mismatches (eager vs graph): {mismatches}")
    for m, v in res["timing_ms"].items():
        print(f"8 one-token prompts, {m:<18} host {v['host_median']:7.1f} ms   gpu {v['gpu_median']:7.1f} ms")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f)
    ok = not any(mismatches.values())
    print(f"wrote {args.out}")
    print("ONE-TOKEN STUDY DONE: " + ("ALL IDENTICAL" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
