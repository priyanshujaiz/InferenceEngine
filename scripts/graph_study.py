"""Phase 2 Step 2b: full-step CUDA-graph decode (one graph per KV length, attention included).

1. Capture: one graph for every KV length 1 .. capacity-1; capture time and GPU memory.
2. Exactness: every request (public + random + shared-prefix) prefilled into a pool slot, then decoded through the
   graphs, teacher-forced against the single-request reference forward; bit-identity per forward.
3. Timing: eager decode vs piecewise graph (B=1) vs full graph at several context lengths, plus 128-token prefill
   chunks at several offsets. Variants are interleaved round by round so GPU clock drift affects all of them
   equally; the SM clock is logged before and after.

    python -m scripts.graph_study --inputs /content/public-inputs.json [--decodes 32] [--rounds 20]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from engine.graphs import FullGraphDecode, GraphedDecode
from engine.model import QwenForward
from scripts.numerics_study import Stats, chunks_of, reference, study_requests

CAPACITY = 768 + 64  # longest prompt + longest output
SLOTS = 8


def sm_clock() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception as exc:  # nvidia-smi missing
        return f"unavailable ({exc})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--decodes", type=int, default=32)
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--out", default="results/runs/graph_study.json")
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only; no graphs, no timings)")
    args = ap.parse_args()

    if args.tiny:
        from harness.tiny import tiny_context
        ctx, env = tiny_context(dtype=torch.float16), {"gpu": "cpu-tiny"}
    else:
        from harness.context import environment, load_context
        ctx = load_context()
        env = environment()
    fwd = QwenForward(ctx.target)
    dev = fwd.device
    cuda = dev.type == "cuda"
    if not cuda:  # make the CUDA-only calls harmless for the CPU dry run
        torch.cuda.synchronize = lambda *a, **k: None
        torch.cuda.memory_allocated = torch.cuda.memory_reserved = lambda *a, **k: 0
    res: dict = {"environment": env, "capacity": CAPACITY, "slots": SLOTS}

    with torch.inference_mode():
        # 1. capture ---------------------------------------------------------------------------------------------
        pool = fwd.new_pool(SLOTS, CAPACITY)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20
        t0 = time.perf_counter()
        full = FullGraphDecode(fwd, pool, progress=100)
        torch.cuda.synchronize()
        capture_s = time.perf_counter() - t0
        after = torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20
        res["capture"] = {"graphs": len(full.graphs), "seconds": capture_s,
                          "allocated_mib_before_after": [before[0], after[0]],
                          "reserved_mib_before_after": [before[1], after[1]],
                          "pool_mib": sum(t.numel() * t.element_size() for t in pool.k + pool.v) / 2**20}
        print(f"captured {len(full.graphs)} graphs in {capture_s:.1f} s; allocated {before[0]:.0f} -> {after[0]:.0f} MiB,"
              f" reserved {before[1]:.0f} -> {after[1]:.0f} MiB (pool {res['capture']['pool_mib']:.0f} MiB)", flush=True)

        # 2. exactness -------------------------------------------------------------------------------------------
        inputs = json.loads(Path(args.inputs).read_text())
        t0 = time.perf_counter()
        st_prefill, st_decode = Stats(), Stats()
        n = 0
        for i, (rid, prompt) in enumerate(study_requests(inputs, args.random)):
            ref = reference(fwd, rid, prompt, args.decodes)
            slot = i % SLOTS
            cache = pool.cache(slot)
            for s, chunk in enumerate(chunks_of(prompt, dev)):
                st_prefill.add(ref.chunk_logits[s], fwd.forward(chunk, cache), f"{rid}@chunk{s}")
            for s in range(args.decodes):
                st_decode.add(ref.decode_logits[s], full.step(ref.tokens[s], slot, cache).clone(), f"{rid}@decode{s}")
            n += 1
        res["exactness"] = {"requests": n, "prefill_into_pool": st_prefill.to_json(), "full_graph_decode": st_decode.to_json()}
        print(st_prefill.line("prefill into pool slot") + f"  [{n} requests]", flush=True)
        print(st_decode.line("full-graph decode") + f"  [{time.perf_counter() - t0:.0f} s]", flush=True)

        # 3. interleaved timing ----------------------------------------------------------------------------------
        res["clock_before"] = sm_clock()
        print(f"SM clock before timing: {res['clock_before']}", flush=True)
        gen = torch.Generator().manual_seed(0)
        piece = GraphedDecode(fwd, 1)
        variants = {}
        for ctx_len in (128, 512, 768):
            prompt = torch.randint(0, 151_643, (ctx_len,), generator=gen).tolist()
            slot = len(variants) // 3 % SLOTS
            pcache = pool.cache(slot)
            for chunk in chunks_of(prompt, dev):
                fwd.forward(chunk, pcache)
            own = pcache.clone(capacity=CAPACITY)

            def reset(c=pcache, o=own, n=ctx_len):
                c.length, o.length = n, n

            variants[f"eager decode ctx{ctx_len}"] = (lambda o=own: fwd.forward(torch.tensor([42], device=dev), o), reset)
            variants[f"piecewise graph ctx{ctx_len}"] = (lambda o=own: piece.step([42], [o]), reset)
            variants[f"full graph ctx{ctx_len}"] = (lambda s=slot, c=pcache: full.step(42, s, c), reset)
        for off in (0, 256, 640):
            c = fwd.new_cache(CAPACITY)
            p = torch.randint(0, 151_643, (off + 128,), generator=gen).to(dev)
            for chunk in chunks_of(p[:off].tolist(), dev) if off else []:
                fwd.forward(chunk, c)
            x = p[off:off + 128]
            variants[f"prefill chunk128 @{off}"] = (lambda c=c, x=x: fwd.forward(x, c),
                                                    lambda c=c, n=off: setattr(c, "length", n))
        times: dict[str, list[float]] = {k: [] for k in variants}
        for r in range(args.rounds + 2):
            for name, (fn, reset) in variants.items():
                reset()
                torch.cuda.synchronize()
                t = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                if r >= 2:
                    times[name].append((time.perf_counter() - t) * 1000)
        res["clock_after"] = sm_clock()
        res["timing_ms"] = {k: {"median": statistics.median(v), "min": min(v), "max": max(v)} for k, v in times.items()}
        for k, v in res["timing_ms"].items():
            print(f"{k:<28} median {v['median']:7.2f}  min {v['min']:7.2f}  max {v['max']:7.2f} ms", flush=True)
        print(f"SM clock after timing: {res['clock_after']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}\nGRAPH STUDY DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
