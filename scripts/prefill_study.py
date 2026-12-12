"""Lone-prefill study (b_syn2 regression): one request's prefill on an otherwise idle engine, baseline path vs ours.

Times each 128-token chunk of a prompt (default 440 tokens: 128, 128, 128, 56) with CUDA events, for:
  baseline   Hugging Face forward with a DynamicCache (engine/runner.py SingleSequence: the baseline and the oracle)
  ours       QwenForward into a cache from CacheManager (pre-sized to prompt + output, zero-filled), as the engine
  ours+alloc the same, timing the KV allocation too (first chunk includes it)
each run "warm" (back to back) and "after idle" (sleep before the prefill, as when a request arrives alone after a gap).
Rounds interleave the paths. Also checks that the paths' final logits are bit-identical.

    python -m scripts.prefill_study [--prompt 440] [--output 12] [--idle 2.0] [--rounds 8] [--out results/runs/x.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from engine.kv_cache import CacheManager
from engine.runner import PREFILL_CHUNK, SingleSequence
from engine.runtime import get_runtime


def sm_clock() -> str:
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=440)
    ap.add_argument("--output", type=int, default=12)
    ap.add_argument("--idle", type=float, default=2.0)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--out", default="results/runs/prefill_study.json")
    args = ap.parse_args()

    from harness.context import environment, load_context
    ctx = load_context()
    rt = get_runtime(ctx.target, ctx.max_active)
    fwd, model = rt.fwd, ctx.target
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 150_000, (args.prompt,), generator=g).tolist()
    prompt = torch.tensor(ids, device="cuda")
    chunks = [(s, min(s + PREFILL_CHUNK, len(ids))) for s in range(0, len(ids), PREFILL_CHUNK)]

    def run(path: str):
        """Returns per-chunk ms (CUDA events), host total ms, final logits."""
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(chunks) + 1)]
        t = time.perf_counter()
        events[0].record()
        if path == "baseline":
            seq = SingleSequence(ids, "cuda")
            for j in range(len(chunks)):
                end = chunks[j][1]
                logits = seq._forward(model, seq.prompt[seq.prefilled:end])
                seq.prefilled = end
                events[j + 1].record()
        else:
            kv = CacheManager(fwd)
            if path == "ours+alloc":
                cache = kv.allocate("r", len(ids) + args.output)
            else:
                cache = kv.allocate("r", len(ids) + args.output)
                torch.cuda.synchronize()
                events[0].record()
                t = time.perf_counter()
            for j, (a, b) in enumerate(chunks):
                logits = fwd.forward(prompt[a:b], cache)
                events[j + 1].record()
        token = int(torch.argmax(logits))  # the engine reads the first token on the host
        host = (time.perf_counter() - t) * 1000
        torch.cuda.synchronize()
        return [events[j].elapsed_time(events[j + 1]) for j in range(len(chunks))], host, logits.clone(), token

    paths = ("baseline", "ours", "ours+alloc")
    res = {"environment": environment(), "args": vars(args), "clock_before": sm_clock(), "rounds": []}
    with torch.inference_mode():
        for _ in range(2):  # warm up every path
            for p in paths:
                run(p)
        ref = run("baseline")[2]
        identical = True
        for r in range(args.rounds):
            for mode in ("warm", "idle"):
                for p in (paths if r % 2 == 0 else paths[::-1]):
                    if mode == "idle":
                        time.sleep(args.idle)
                    chunk_ms, host, logits, _ = run(p)
                    identical &= torch.equal(logits, ref)
                    res["rounds"].append({"round": r, "mode": mode, "path": p, "chunk_ms": chunk_ms, "host_ms": host})
    res["clock_after"] = sm_clock()
    res["logits_identical"] = identical
    print(f"SM clock before: {res['clock_before']}")
    print(f"{'path':<12}{'mode':<6}{'host total':>11}  per-chunk GPU ms (medians)")
    summary = {}
    for p in paths:
        for mode in ("warm", "idle"):
            rows = [x for x in res["rounds"] if x["path"] == p and x["mode"] == mode]
            per = [statistics.median(x["chunk_ms"][j] for x in rows) for j in range(len(chunks))]
            host = statistics.median(x["host_ms"] for x in rows)
            summary[f"{p}/{mode}"] = {"host_ms": host, "chunk_ms": per}
            print(f"{p:<12}{mode:<6}{host:11.1f}  " + "  ".join(f"{c:6.1f}" for c in per))
    res["summary"] = summary
    print(f"SM clock after: {res['clock_after']}; final logits bit-identical across paths: {identical}")
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(f"wrote {args.out}")
    print("PREFILL STUDY DONE" + ("" if identical else ": LOGITS DIFFER"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
