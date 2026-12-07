"""Phase 2 cost profile: what each kind of forward costs on this GPU.

Each item is timed `--reps` times after warmup. `wall` is host time with a synchronize before and after (what an
engine step pays, including Python and kernel-launch overhead); `gpu` is CUDA-event time (device work only).
wall - gpu is roughly the launch overhead that CUDA graphs can remove.

    python -m scripts.profile_costs [--reps 15] [--out results/runs/cost_profile.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from engine.graphs import GraphedDecode
from engine.model import KVCache, QwenForward

CHUNK = 128


def timed(fn, reset, reps: int, warm: int = 3) -> dict:
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    walls, gpus = [], []
    for i in range(warm + reps):
        reset()
        sync()
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        if cuda:
            start.record()
        fn()
        if cuda:
            end.record()
        sync()
        if i >= warm:
            walls.append((time.perf_counter() - t0) * 1000)
            gpus.append(start.elapsed_time(end) if cuda else float("nan"))
    return {"wall_ms": statistics.median(walls), "gpu_ms": statistics.median(gpus)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", default="results/runs/cost_profile.json")
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only; timings meaningless)")
    args = ap.parse_args()

    if args.tiny:
        from harness.tiny import tiny_context
        ctx, environment = tiny_context(dtype=torch.float16), (lambda: {"gpu": "cpu-tiny"})
    else:
        from harness.context import environment, load_context
        ctx = load_context()
    fwd = QwenForward(ctx.target)
    dev = fwd.device
    gen = torch.Generator().manual_seed(0)
    rows: dict[str, dict] = {}

    def prompt(n):
        return torch.randint(0, 151_643, (n,), generator=gen).to(dev)

    def filled(n: int, capacity: int = 900) -> KVCache:
        c = fwd.new_cache(capacity)
        p = prompt(n)
        for i in range(0, n, CHUNK):
            fwd.forward(p[i:i + CHUNK], c)
        return c

    def keep(caches, lengths):
        def reset():
            for c, n in zip(caches, lengths):
                c.length = n
        return reset

    def add(name, fn, reset):
        rows[name] = timed(fn, reset, args.reps)
        r = rows[name]
        print(f"{name:<36} wall {r['wall_ms']:7.2f} ms   gpu {r['gpu_ms']:7.2f} ms", flush=True)

    tok = torch.tensor([42], device=dev)
    with torch.inference_mode():
        # HF decode for reference (what the baseline runs)
        hf_cache = DynamicCache()
        p = prompt(512)
        for i in range(0, 512, CHUNK):
            ctx.target(input_ids=p[None, i:i + CHUNK], past_key_values=hf_cache, use_cache=True)
        add("hf decode ctx512", lambda: ctx.target(input_ids=tok[None], past_key_values=hf_cache, use_cache=True),
            lambda: hf_cache.crop(512))

        for n in (128, 512, 768):
            c = filled(n)
            add(f"ours decode ctx{n}", lambda c=c: fwd.forward(tok, c), keep([c], [n]))

        caches = [filled(512) for _ in range(8)]
        for b in range(1, 9):
            segs = [(tok, c) for c in caches[:b]]
            add(f"ragged decode B={b} ctx512", lambda segs=segs: fwd.forward_ragged(segs), keep(caches[:b], [512] * b))
        add("ragged-gathered decode B=8", lambda: fwd.forward_ragged([(tok, c) for c in caches], head="gathered"),
            keep(caches, [512] * 8))
        add("padded decode B=8", lambda: fwd.forward_ragged([(tok, c) for c in caches], attn="padded"),
            keep(caches, [512] * 8))

        for b in (1, 2, 4, 8):
            g = GraphedDecode(fwd, b)
            add(f"graph decode B={b} ctx512", lambda g=g, b=b: g.step([42] * b, caches[:b]), keep(caches[:b], [512] * b))
            del g
        mixed = [filled(n) for n in (1, 128, 256, 300, 512, 600, 700, 768)]
        g = GraphedDecode(fwd, 8)
        add("graph decode B=8 mixed ctx", lambda: g.step([42] * 8, mixed), keep(mixed, [c.length for c in mixed]))
        del g

        for size in (32, 64, 128, 256, 512, 768):
            c = fwd.new_cache(900)
            x = prompt(size)
            add(f"prefill chunk {size} @0", lambda c=c, x=x: fwd.forward(x, c), keep([c], [0]))
            add(f"prefill chunk {size} @0 last-only", lambda c=c, x=x: fwd.forward(x, c, last_only=True), keep([c], [0]))
        for off in (256, 640):
            c = filled(off)
            x = prompt(CHUNK)
            add(f"prefill chunk 128 @{off}", lambda c=c, x=x: fwd.forward(x, c), keep([c], [off]))

        for b in (1, 4, 7):
            c = filled(256)
            x = prompt(CHUNK)
            segs = [(x, c)] + [(tok, d) for d in caches[:b]]
            add(f"fused chunk128 + {b} decodes", lambda segs=segs: fwd.forward_ragged(segs),
                keep([c] + caches[:b], [256] + [512] * b))
        xs = [prompt(CHUNK) for _ in range(2)]
        cs = [filled(256) for _ in range(2)]
        add("prefill 2 chunks batched @256", lambda: fwd.forward_ragged(list(zip(xs, cs))), keep(cs, [256, 256]))

    out = {"environment": environment(), "reps": args.reps, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}\nCOST PROFILE DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
