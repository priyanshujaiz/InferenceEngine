"""Phase 5: short-prefill graphs (engine/graphs.py GraphedChunk): capture cost, bit-identity, lone-prompt timing.

1. Capture: time and GPU memory for piecewise graphs of every chunk length 1..128 (no padding).
2. Exactness: for every length T = 1..128 at offsets 0 / 128 / 384 / 640 (first chunk, later chunks with the offset
   mask), graph chunk vs the eager chunk forward (QwenForward.forward, the engine's verified path): last-row logits
   and the KV written, bit for bit; then whole prompts chunk by chunk (each chunk through its own length's graphs).
3. Timing: a lone prompt on an otherwise idle engine (b_single / b_syn2 type), eager vs graph, host time from the
   first launch until the first token is on the host (chunks launched back to back without waiting, as the engine
   does when nothing decodes) and CUDA-event GPU time. Rounds interleave the paths with the order rotated; optionally
   each round after `--idle` seconds of idle (T4 only: the 4060 drops to 390 MHz when idle).

    python -m scripts.prefill_graph_study [--rounds 15] [--idle 0] [--out results/runs/prefill_graph_study.json]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from engine.graphs import GraphedChunk
from engine.runner import PREFILL_CHUNK
from engine.runtime import get_runtime
from scripts.graph_study import sm_clock

OFFSETS = (0, 128, 384, 640)
PROMPTS = (2, 8, 28, 64, 100, 128, 200, 440, 768)  # lone-prompt lengths timed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--idle", type=float, default=0.0, help="seconds idle before each timed run (T4 only)")
    ap.add_argument("--prompts", type=int, default=20, help="whole random prompts checked chunk by chunk")
    ap.add_argument("--out", default="results/runs/prefill_graph_study.json")
    args = ap.parse_args()

    from harness.context import environment, load_context
    ctx = load_context()
    rt = get_runtime(ctx.target, ctx.max_active)
    fwd, dev = rt.fwd, rt.fwd.device
    sync = lambda: torch.cuda.synchronize(dev)  # noqa: E731
    res: dict = {"environment": environment(), "clock_before": sm_clock()}
    print("SM clock before:", res["clock_before"])

    with torch.inference_mode():
        sync()
        mem0 = torch.cuda.memory_allocated(dev)
        reserved0 = torch.cuda.memory_reserved(dev)
        t0 = time.perf_counter()
        graphs = GraphedChunk(fwd)
        sync()
        res["capture"] = {"seconds": time.perf_counter() - t0, "graphs": sum(len(g) for g in graphs.graphs.values()),
                          "allocated_mib": (torch.cuda.memory_allocated(dev) - mem0) / 2**20,
                          "reserved_mib": (torch.cuda.memory_reserved(dev) - reserved0) / 2**20}
        print(f"capture: {res['capture']['graphs']} graphs in {res['capture']['seconds']:.1f} s, "
              f"+{res['capture']['allocated_mib']:.0f} MiB allocated, +{res['capture']['reserved_mib']:.0f} MiB reserved")

        # 2. exactness per length and offset
        gen = torch.Generator().manual_seed(5)
        mism = {"logits": 0, "kv": 0, "checked": 0, "argmax": 0}
        bad = []
        cap = max(OFFSETS) + PREFILL_CHUNK
        for off in OFFSETS:
            prefix = torch.randint(0, 151_643, (off,), generator=gen).to(dev)
            base = fwd.new_cache(cap)
            for s in range(0, off, PREFILL_CHUNK):
                fwd.forward(prefix[s:s + PREFILL_CHUNK], base)
            ref, var = fwd.new_cache(cap), fwd.new_cache(cap)
            for t in range(1, PREFILL_CHUNK + 1):
                x = torch.randint(0, 151_643, (t,), generator=gen).to(dev)
                for c in (ref, var):
                    for i in range(len(c.k)):
                        c.k[i][:, :, :off] = base.k[i][:, :, :off]
                        c.v[i][:, :, :off] = base.v[i][:, :, :off]
                    c.length = off
                le = fwd.forward(x, ref).clone()
                lg = graphs.forward(x, var).clone()
                kv_ok = all(torch.equal(a[:, :, off:off + t], b[:, :, off:off + t])
                            for a, b in zip(ref.k + ref.v, var.k + var.v))
                mism["checked"] += 1
                mism["logits"] += not torch.equal(le, lg)
                mism["argmax"] += int(le.argmax()) != int(lg.argmax())
                mism["kv"] += not kv_ok
                if not (torch.equal(le, lg) and kv_ok):
                    bad.append((off, t))
        rng = random.Random(6)
        for n in range(args.prompts):
            length = rng.choice([rng.randrange(2, 129), rng.randrange(129, 769)])
            p = torch.randint(0, 151_643, (length,), generator=gen).to(dev)
            ref, var = fwd.new_cache(length + 1), fwd.new_cache(length + 1)
            for s in range(0, length, PREFILL_CHUNK):
                le = fwd.forward(p[s:s + PREFILL_CHUNK], ref).clone()
                lg = graphs.forward(p[s:s + PREFILL_CHUNK], var).clone()
                mism["checked"] += 1
                mism["logits"] += not torch.equal(le, lg)
                mism["argmax"] += int(le.argmax()) != int(lg.argmax())
            kv_ok = all(torch.equal(a[:, :, :length], b[:, :, :length]) for a, b in zip(ref.k + ref.v, var.k + var.v))
            mism["kv"] += not kv_ok
            if not kv_ok:
                bad.append(("prompt", length))
        res["mismatches"], res["mismatch_cases"] = mism, bad[:50]
        print(f"exactness: {mism['checked']} chunks checked, logits mismatches {mism['logits']}, "
              f"argmax {mism['argmax']}, KV {mism['kv']}" + (f"; first bad {bad[:5]}" if bad else ""))

        # 3. lone-prompt timing
        def lone(length: int, path: str, prompt: torch.Tensor) -> tuple[float, float]:
            cache = fwd.new_cache(length + 16)
            run = fwd.forward if path == "eager" else graphs.forward
            sync()
            if args.idle:
                time.sleep(args.idle)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            e0.record()
            for s in range(0, length, PREFILL_CHUNK):
                logits = run(prompt[s:s + PREFILL_CHUNK], cache)
            token = torch.argmax(logits)
            e1.record()
            int(token)
            host = (time.perf_counter() - t) * 1000
            sync()
            return host, e0.elapsed_time(e1)

        res["timing_ms"] = {}
        for length in PROMPTS:
            prompt = torch.randint(0, 151_643, (length,), generator=gen).to(dev)
            times = {"eager": [], "graph": []}
            for r in range(args.warmup + args.rounds):
                for path in (("eager", "graph") if r % 2 == 0 else ("graph", "eager")):
                    h, g = lone(length, path, prompt)
                    if r >= args.warmup:
                        times[path].append((h, g))
            row = {p: {"host_median": statistics.median(h for h, _ in v), "gpu_median": statistics.median(g for _, g in v),
                       "host_min": min(h for h, _ in v), "host_max": max(h for h, _ in v)} for p, v in times.items()}
            row["host_ratio"] = row["graph"]["host_median"] / row["eager"]["host_median"]
            res["timing_ms"][length] = row
            print(f"lone {length:>3}-token prompt: eager host {row['eager']['host_median']:6.1f} "
                  f"[{row['eager']['host_min']:.1f}–{row['eager']['host_max']:.1f}]  graph host "
                  f"{row['graph']['host_median']:6.1f} [{row['graph']['host_min']:.1f}–{row['graph']['host_max']:.1f}]  "
                  f"ratio {row['host_ratio']:.3f}   gpu {row['eager']['gpu_median']:.1f} / {row['graph']['gpu_median']:.1f}")

    res["clock_after"] = sm_clock()
    print("SM clock after:", res["clock_after"])
    ok = mism["logits"] == 0 and mism["kv"] == 0
    res["all_identical"] = ok
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")
    print("PREFILL GRAPH STUDY DONE: " + ("ALL IDENTICAL" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
