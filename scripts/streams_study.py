"""Phase 2 Step 2c: decode several requests concurrently on separate CUDA streams.

Each request keeps its own single-request kernels (one decoder instance per request: own static buffers and own
graph memory pool), so results should stay bit-identical; the question is whether overlapping them raises the
achieved memory bandwidth above the ~160 GB/s of one decode, or whether the T4's 70 W power cap is the ceiling.

1. Exactness: requests decoded 4 at a time, concurrently on 4 streams (piecewise graphs), teacher-forced against
   the single-request reference forward.
2. Timing: one decode for each of N requests (N = 1, 2, 3, 4, 8), sequentially on one stream vs concurrently on N
   streams, with piecewise graphs and with full-step graphs; rounds interleaved; host issue time (until the last
   launch returns) reported separately from total time; concurrent logits checked bit-for-bit against sequential.
   Also (Phase 4 decode-scaling diagnosis): CUDA-event time per round (GPU timeline from the first launch to the
   last stream's end; it includes GPU idle time while the host is still launching), and the engine's real decode
   path (`ExactBackend.decode`: piecewise graphs + per-stream argmax + host reads, N = 1–8) in the same rounds.
   Host-launch bound shows as issue ≈ total, and as full graphs (one launch per decode) far below piecewise.
   A pure-Python loop timed before and after gives a CPU-speed reference for comparing Colab machines.

    python -m scripts.streams_study --inputs /content/public-inputs.json [--decodes 24] [--rounds 15] [--out ...]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.backend import ExactBackend
from engine.graphs import FullGraphDecode, GraphedDecode
from engine.model import QwenForward
from engine.runtime import get_runtime
from scripts.graph_study import CAPACITY, sm_clock
from scripts.numerics_study import Stats, chunks_of, reference, study_requests


class Streams:
    """Run one callable per request, each on its own CUDA stream (or inline on CPU)."""

    def __init__(self, n: int, cuda: bool):
        self.cuda = cuda
        self.streams = [torch.cuda.Stream() for _ in range(n)] if cuda else [None] * n

    def run(self, fns, concurrent: bool = True) -> tuple[list, float]:
        """Returns the results and the host time (ms) until the last call returned (before synchronizing)."""
        if not self.cuda or not concurrent:
            t = time.perf_counter()
            out = [fn() for fn in fns]
            return out, (time.perf_counter() - t) * 1000
        cur = torch.cuda.current_stream()
        for s in self.streams[:len(fns)]:
            s.wait_stream(cur)
        t = time.perf_counter()
        out = []
        for s, fn in zip(self.streams, fns):
            with torch.cuda.stream(s):
                out.append(fn())
        issue = (time.perf_counter() - t) * 1000
        for s in self.streams[:len(fns)]:
            cur.wait_stream(s)
        return out, issue


def cpu_probe_ms() -> float:
    """Median time of a fixed pure-Python loop: a host-speed reference (launch cost scales with it)."""
    times = []
    for _ in range(5):
        t = time.perf_counter()
        x = 0
        for i in range(200_000):
            x += i & 7
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--decodes", type=int, default=24)
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out", default="results/runs/streams_study.json")
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only)")
    args = ap.parse_args()

    if args.tiny:
        from harness.tiny import tiny_context
        ctx, env = tiny_context(dtype=torch.float16), {"gpu": "cpu-tiny"}
    else:
        from harness.context import environment, load_context
        ctx, env = load_context(), None
        env = environment()
    fwd = QwenForward(ctx.target)
    dev = fwd.device
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    res: dict = {"environment": env}

    with torch.inference_mode():
        # 1. exactness under concurrency (piecewise graphs, 4 streams) -----------------------------------------
        n = 4
        decs = [GraphedDecode(fwd, 1) for _ in range(n)]
        streams = Streams(8, cuda)
        inputs = json.loads(Path(args.inputs).read_text())
        refs = [reference(fwd, rid, p, args.decodes) for rid, p in study_requests(inputs, args.random)]
        st = Stats()
        t0 = time.perf_counter()
        for g in range(0, len(refs) - n + 1, n):
            group = refs[g:g + n]
            caches = [r.cache.clone() for r in group]
            for s in range(args.decodes):
                fns = [lambda d=d, r=r, c=c: d.step([r.tokens[s]], [c])[0] for d, r, c in zip(decs, group, caches)]
                outs, _ = streams.run(fns)
                sync()
                for r, o in zip(group, outs):
                    st.add(r.decode_logits[s], o, f"{r.rid}@decode{s}")
        res["exactness_4_streams"] = st.to_json()
        print(st.line("4 streams, piecewise") + f"  [{time.perf_counter() - t0:.0f} s]", flush=True)
        del refs

        # 2. timing: sequential vs concurrent ------------------------------------------------------------------
        res["cpu_probe_ms_before"] = cpu_probe_ms()
        res["clock_before"] = sm_clock() if cuda else "cpu"
        print(f"SM clock before timing: {res['clock_before']}", flush=True)
        gen = torch.Generator().manual_seed(0)
        pool = fwd.new_pool(8, CAPACITY)
        lengths = [512] * 8
        caches = []
        for j, L in enumerate(lengths):
            c = pool.cache(j)
            for chunk in chunks_of(torch.randint(0, 151_643, (L,), generator=gen).tolist(), dev):
                fwd.forward(chunk, c)
            caches.append(c)
        piece = [GraphedDecode(fwd, 1) for _ in range(8)]
        full = [FullGraphDecode(fwd, pool, lengths=[L]) for L in lengths]
        if not cuda:
            full = [FullGraphDecode(fwd, pool, use_graphs=False) for _ in lengths]

        def reset():
            for c, L in zip(caches, lengths):
                c.length = L

        # the engine's own decode path: its runtime (piecewise decoders + streams) and backend, same caches
        backend = ExactBackend(get_runtime(ctx.target, 8))
        seqs = [SimpleNamespace(prompt=torch.zeros(L, dtype=torch.long, device=dev), prefilled=L, tokens=[42], cache=c)
                for c, L in zip(caches, lengths)]

        variants = {}
        for k in (1, 2, 3, 4, 8):
            pf = [lambda d=d, c=c: d.step([42], [c])[0] for d, c in zip(piece[:k], caches[:k])]
            ff = [lambda d=d, j=j, c=c: d.step(42, j, c).clone() for j, (d, c) in enumerate(zip(full[:k], caches[:k]))]
            for kind, fns in (("piecewise", pf), ("full", ff)):
                variants[f"{kind} N={k} sequential"] = (fns, False)
                variants[f"{kind} N={k} concurrent"] = (fns, True)
            variants[f"engine N={k} concurrent"] = (seqs[:k], None)
        times = {name: [] for name in variants}
        issues = {name: [] for name in variants}
        gpu = {name: [] for name in variants}
        mismatch = {}
        for r in range(args.rounds + 2):
            seq_out = {}
            for name, (fns, conc) in variants.items():
                reset()
                sync()
                if cuda:
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ev0.record()
                t = time.perf_counter()
                if conc is None:  # engine path: tokens are read back on the host inside the generator
                    outs = [tok for _, tok in backend.decode(fns)]
                    issue = (time.perf_counter() - t) * 1000
                else:
                    outs, issue = streams.run(fns, concurrent=conc)
                if cuda:
                    ev1.record()
                sync()
                total = (time.perf_counter() - t) * 1000
                if r >= 2:
                    times[name].append(total)
                    issues[name].append(issue)
                    gpu[name].append(ev0.elapsed_time(ev1) if cuda else total)
                if conc is None:
                    continue
                key = name.rsplit(" ", 1)[0]
                if not conc:
                    seq_out[key] = [o.clone() for o in outs]
                else:
                    same = all(torch.equal(a, b) for a, b in zip(seq_out[key], outs))
                    mismatch[key] = mismatch.get(key, 0) + (not same)
        res["clock_after"] = sm_clock() if cuda else "cpu"
        res["cpu_probe_ms_after"] = cpu_probe_ms()
        res["timing_ms"] = {k: {"median": statistics.median(v), "min": min(v), "max": max(v),
                                "issue_median": statistics.median(issues[k]),
                                "gpu_event_median": statistics.median(gpu[k])} for k, v in times.items()}
        res["concurrent_vs_sequential_rounds_differing"] = mismatch
        print(f"{'variant':<28} {'total ms':>9} {'per decode':>11} {'issue ms':>9} {'gpu ev ms':>10} {'max':>7}")
        for k, v in res["timing_ms"].items():
            nreq = int(k.split("N=")[1].split()[0])
            print(f"{k:<28} {v['median']:9.2f} {v['median'] / nreq:11.2f} {v['issue_median']:9.2f}"
                  f" {v['gpu_event_median']:10.2f} {v['max']:7.2f}", flush=True)
        print("concurrent rounds whose logits differ from sequential:", mismatch, flush=True)
        print(f"SM clock after timing: {res['clock_after']}", flush=True)
        print(f"CPU probe (pure-Python loop) before / after: {res['cpu_probe_ms_before']:.1f} /"
              f" {res['cpu_probe_ms_after']:.1f} ms", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}\nSTREAMS STUDY DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
