"""Phase 4 step 2b: prefill chunk on its own stream beside the decodes (prefill concurrency).

Uses the engine's own runtime and backend (`launch_decodes` / `read_decodes`, prefill stream). For N decoding
requests (KV length 512) and one 128-token chunk at several offsets, each round runs:

- decodes alone (N decodes, no chunk) and chunk alone;
- serial: the decodes, then the chunk (Phase 3 order, the ablation);
- overlapped: the decodes launched, the chunk launched on the prefill stream, then tokens read (the optimized step).

Exactness: every decode's logits and the chunk's logits and written KV are compared bit for bit, overlapped vs serial.
Timing (host clock from the first launch): when each decode's token is host-ready (what a stream's gap sees), the
step total, and the slowdown of each decode under overlap vs decodes alone. Rounds are interleaved; SM clock and a
CPU probe are recorded before and after.

    python -m scripts.overlap_study [--rounds 15] [--out results/runs/overlap_study.json]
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
from engine.runtime import get_runtime
from scripts.graph_study import sm_clock
from scripts.streams_study import cpu_probe_ms

CAPACITY = 832
DECODE_LEN = 512
NS = (0, 1, 2, 4, 7)  # decoding requests beside one prefilling request (8 slots)
OFFSETS = (0, 256, 640)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out", default="results/runs/overlap_study.json")
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only)")
    args = ap.parse_args()
    if args.tiny:
        from harness.tiny import tiny_context
        ctx, env = tiny_context(dtype=torch.float16), {"gpu": "cpu-tiny"}
    else:
        from harness.context import environment, load_context
        ctx = load_context()
        env = environment()
    rt = get_runtime(ctx.target, 8)
    fwd, be = rt.fwd, ExactBackend(rt)
    dev = fwd.device
    cuda = dev.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(dev)) if cuda else (lambda: None)
    ps = rt.prefill_stream
    on_ps = (lambda: torch.cuda.stream(ps)) if cuda else contextlib.nullcontext
    gen = torch.Generator().manual_seed(0)

    def rand(n):
        return torch.randint(0, 151_643, (n,), generator=gen).to(dev)

    res: dict = {"environment": env, "decode_kv_length": DECODE_LEN, "ns": NS, "offsets": OFFSETS}
    with torch.inference_mode():
        dseqs = []
        for _ in range(max(NS)):
            c = fwd.new_cache(CAPACITY)
            p = rand(DECODE_LEN)
            for s in range(0, DECODE_LEN, 128):
                fwd.forward(p[s:s + 128], c)
            dseqs.append(SimpleNamespace(prompt=p, prefilled=DECODE_LEN, tokens=[42], cache=c))
        cseqs = {}
        for off in OFFSETS:
            c = fwd.new_cache(CAPACITY)
            p = rand(off + 128)
            for s in range(0, off, 128):
                fwd.forward(p[s:s + 128], c)
            cseqs[off] = SimpleNamespace(prompt=p, prefilled=off, tokens=[], cache=c)
        sync()

        def reset(n, off):
            for d in dseqs[:n]:
                d.cache.length = DECODE_LEN
            if off is not None:
                cseqs[off].cache.length = off
                cseqs[off].prefilled = off

        def chunk_out(off):
            cs = cseqs[off]
            return [t[:, :, off:off + 128].clone() for t in cs.cache.k + cs.cache.v]  # the chunk's keys and values

        def run(mode, n, off):
            """Returns (token ready times ms, step total ms, decode logits, chunk logits, chunk KV)."""
            reset(n, off)
            sync()
            t0 = time.perf_counter()
            ready, logits, clog = [], [], None
            if mode in ("serial", "decodes"):
                pending = be.launch_decodes(dseqs[:n])
                for _ in be.read_decodes(pending):
                    ready.append((time.perf_counter() - t0) * 1000)
                logits = [p[3] for p in pending]
                if mode == "serial":
                    clog = fwd.forward(cseqs[off].prompt[off:], cseqs[off].cache)
                    int(torch.argmax(clog))
            elif mode == "chunk":
                clog = fwd.forward(cseqs[off].prompt[off:], cseqs[off].cache)
                int(torch.argmax(clog))
            else:  # overlapped, as Engine._overlapped
                pending = be.launch_decodes(dseqs[:n])
                if cuda:
                    ps.wait_stream(torch.cuda.current_stream())
                with on_ps():
                    clog = fwd.forward(cseqs[off].prompt[off:], cseqs[off].cache)
                    tok = torch.argmax(clog)
                for _ in be.read_decodes(pending):
                    ready.append((time.perf_counter() - t0) * 1000)
                with on_ps():
                    int(tok)
                logits = [p[3] for p in pending]
            sync()
            total = (time.perf_counter() - t0) * 1000
            kv = chunk_out(off) if clog is not None else None
            return ready, total, logits, clog, kv

        res["cpu_probe_ms_before"] = cpu_probe_ms()
        res["clock_before"] = sm_clock() if cuda else "cpu"
        print(f"SM clock before: {res['clock_before']}", flush=True)
        cases = [(n, off) for n in NS for off in OFFSETS]
        rec = {f"N={n} off={off}": {m: {"total": [], "ready_max": [], "ready_mean": []} for m in
                                     ("decodes", "chunk", "serial", "overlapped")} for n, off in cases}
        mism = {k: 0 for k in rec}
        compared = 0
        for r in range(args.rounds + 2):
            for n, off in cases:
                key = f"N={n} off={off}"
                out = {}
                for mode in ("decodes", "chunk", "serial", "overlapped"):
                    if mode == "decodes" and n == 0:
                        continue
                    out[mode] = run(mode, n, off)
                    ready, total = out[mode][:2]
                    if r >= 2:
                        rec[key][mode]["total"].append(total)
                        if ready:
                            rec[key][mode]["ready_max"].append(max(ready))
                            rec[key][mode]["ready_mean"].append(statistics.mean(ready))
                s, o = out["serial"], out["overlapped"]
                same = all(torch.equal(a, b) for a, b in zip(s[2], o[2])) and torch.equal(s[3], o[3]) \
                    and all(torch.equal(a, b) for a, b in zip(s[4], o[4]))
                mism[key] += not same
                compared += n + 1
        res["clock_after"] = sm_clock() if cuda else "cpu"
        res["cpu_probe_ms_after"] = cpu_probe_ms()

    med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    table = {}
    print(f"\n{'case':<16} {'decodes':>8} {'chunk':>7} {'serial':>7} {'overlap':>8} {'ovl/ser':>8}"
          f" {'dec ready: alone':>17} {'overlap':>8} {'slowdown':>9}")
    for key, m in rec.items():
        row = {mode: {k: med(v) for k, v in vals.items()} for mode, vals in m.items()}
        dec_alone = row["decodes"]["ready_max"]
        dec_ovl = row["overlapped"]["ready_max"]
        row["overlap_over_serial"] = row["overlapped"]["total"] / row["serial"]["total"]
        row["decode_slowdown"] = dec_ovl / dec_alone if dec_alone and dec_ovl else None
        table[key] = row
        f = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
        sd = "-" if row["decode_slowdown"] is None else f"{row['decode_slowdown']:.2f}"
        print(f"{key:<16} {f(row['decodes']['total']):>8} {f(row['chunk']['total']):>7} {f(row['serial']['total']):>7}"
              f" {f(row['overlapped']['total']):>8} {row['overlap_over_serial']:8.2f} {f(dec_alone):>17}"
              f" {f(dec_ovl):>8} {sd:>9}", flush=True)
    res["timing_ms"] = table
    res["rounds_differing"] = mism
    res["forwards_compared"] = compared
    print(f"\nrounds where overlapped differs from serial (logits or KV): {mism}")
    print(f"SM clock after: {res['clock_after']}; CPU probe before / after: {res['cpu_probe_ms_before']:.1f} /"
          f" {res['cpu_probe_ms_after']:.1f} ms")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    ok = not any(mism.values())
    print(f"wrote {args.out}\n" + ("OVERLAP STUDY DONE: ALL IDENTICAL" if ok else "OVERLAP STUDY DONE: MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
