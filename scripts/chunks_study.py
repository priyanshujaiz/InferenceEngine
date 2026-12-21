"""Phase 5 step 4: prefill chunks of different requests run concurrently (own streams) vs serially, no decodes.

When nothing decodes, the reference order runs one 128-token chunk per step. This study asks whether k chunks of k
different requests, each on its own CUDA stream (the runtime's decoder streams, idle in such a step), finish sooner
than the same k chunks one after another on one stream.

For k = 2, 3, 4 and three mixes of chunks:
  first   every request's first chunk (offset 0, 128 tokens): a burst of new prompts
  mixed   full chunks at different offsets (0, 256, 512, 640): requests at different points of their prefill
  tail    final chunks of different lengths at different offsets (128@0, 56@128, 100@384, 17@640)
each round runs
  serial      the k chunks back to back on the current stream (the GPU queue never drains: the best serial case)
  concurrent  chunk j launched on stream j (each waits for the current stream first), the current stream then waits
              for all of them
Exactness: every concurrent round's last-row logits and the KV it wrote are compared bit for bit with a serial
reference. Timing: CUDA events on the current stream around the whole set (GPU time) and host time until every
boundary token is on the host. Rounds interleave the two modes with the order rotated; SM clock before and after.

Keep threshold (user, 2026-12-13): concurrent ≤ 0.75 × serial on the T4, exact.

    python -m scripts.chunks_study [--rounds 15] [--out results/runs/chunks_study.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from engine.runtime import get_runtime
from scripts.graph_study import sm_clock

CAPACITY = 832  # 768-token prompt + 64 output tokens
KS = (2, 3, 4)
MIXES = {  # (offset, chunk length) per request, first k used
    "first": [(0, 128)] * 4,
    "mixed": [(0, 128), (256, 128), (512, 128), (640, 128)],
    "tail": [(0, 128), (128, 56), (384, 100), (640, 17)],
}
THRESHOLD = 0.75


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="results/runs/chunks_study.json")
    args = ap.parse_args()

    from harness.context import environment, load_context
    ctx = load_context()
    rt = get_runtime(ctx.target, ctx.max_active)
    fwd, dev = rt.fwd, rt.fwd.device
    streams = rt.streams
    gen = torch.Generator().manual_seed(4)
    res: dict = {"environment": environment(), "threshold": THRESHOLD, "mixes": MIXES, "clock_before": sm_clock(),
                 "cases": {}}
    print("SM clock before:", res["clock_before"])
    all_ok = True

    with torch.inference_mode():
        for mix, spec in MIXES.items():
            # one request per position in the mix: prompt = prefix (computed once, serially) + the chunk under test
            seqs = []
            for off, n in spec:
                prompt = torch.randint(0, 151_643, (off + n,), generator=gen).to(dev)
                cache = fwd.new_cache(CAPACITY)
                for s in range(0, off, 128):
                    fwd.forward(prompt[s:s + 128], cache)
                seqs.append((prompt, cache, off, n))
            torch.cuda.synchronize(dev)

            def serial(group):
                out = []
                for prompt, cache, off, _ in group:
                    cache.length = off
                    out.append(fwd.forward(prompt[off:], cache))
                return out

            def concurrent(group):
                current = torch.cuda.current_stream()
                out = []
                for (prompt, cache, off, _), s in zip(group, streams):
                    cache.length = off
                    s.wait_stream(current)  # earlier work on the current stream (the KV prefix)
                    with torch.cuda.stream(s):
                        out.append(fwd.forward(prompt[off:], cache))
                for s in streams[:len(group)]:
                    current.wait_stream(s)
                return out

            for k in KS:
                group = seqs[:k]
                ref = [x.clone() for x in serial(group)]
                ref_kv = [[t[:, :, off:off + n].clone() for t in cache.k + cache.v] for _, cache, off, n in group]
                torch.cuda.synchronize(dev)
                times = {"serial": [], "concurrent": []}
                mismatches = {"logits": 0, "kv": 0, "rounds_checked": 0}
                for r in range(args.warmup + args.rounds):
                    order = ("serial", "concurrent") if r % 2 == 0 else ("concurrent", "serial")
                    for mode in order:
                        torch.cuda.synchronize(dev)
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        t = time.perf_counter()
                        e0.record()
                        out = (serial if mode == "serial" else concurrent)(group)
                        tokens = [torch.argmax(x) for x in out]
                        e1.record()
                        [int(x) for x in tokens]  # every boundary token on the host
                        host = (time.perf_counter() - t) * 1000
                        torch.cuda.synchronize(dev)
                        if r >= args.warmup:
                            times[mode].append((e0.elapsed_time(e1), host))
                        if mode == "concurrent":
                            mismatches["rounds_checked"] += 1
                            mismatches["logits"] += sum(not torch.equal(a, b) for a, b in zip(out, ref))
                            mismatches["kv"] += sum(
                                not all(torch.equal(t[:, :, off:off + n], rk) for t, rk in zip(cache.k + cache.v, rks))
                                for (_, cache, off, n), rks in zip(group, ref_kv))
                ratios = [c[0] / s[0] for s, c in zip(times["serial"], times["concurrent"])]
                case = {
                    "k": k, "mix": mix, "chunks": spec[:k], "mismatches": mismatches,
                    "serial_gpu_ms": statistics.median(g for g, _ in times["serial"]),
                    "concurrent_gpu_ms": statistics.median(g for g, _ in times["concurrent"]),
                    "serial_host_ms": statistics.median(h for _, h in times["serial"]),
                    "concurrent_host_ms": statistics.median(h for _, h in times["concurrent"]),
                    "ratio_median": statistics.median(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
                }
                case["exact"] = mismatches["logits"] == 0 and mismatches["kv"] == 0
                case["keep"] = case["exact"] and case["ratio_median"] <= THRESHOLD
                all_ok &= case["exact"]
                res["cases"][f"{mix}-k{k}"] = case
                print(f"{mix:<6} k={k}: serial {case['serial_gpu_ms']:7.1f} ms  concurrent "
                      f"{case['concurrent_gpu_ms']:7.1f} ms  ratio {case['ratio_median']:.3f} "
                      f"[{case['ratio_min']:.3f}–{case['ratio_max']:.3f}]  host {case['serial_host_ms']:.1f} / "
                      f"{case['concurrent_host_ms']:.1f}  mismatches {mismatches['logits']}+{mismatches['kv']} "
                      f"over {mismatches['rounds_checked']} rounds  {'KEEP' if case['keep'] else 'miss'}")
            del seqs
            torch.cuda.empty_cache()

    res["clock_after"] = sm_clock()
    print("SM clock after:", res["clock_after"])
    res["all_identical"] = all_ok
    kept = [c for c, v in res["cases"].items() if v["keep"]]
    res["kept_cases"] = kept
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")
    print(f"cases at or below {THRESHOLD} x serial: {kept or 'none'}")
    print("CHUNKS STUDY DONE: " + ("ALL IDENTICAL" if all_ok else "MISMATCH"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
