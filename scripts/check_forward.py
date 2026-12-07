"""Compare our forward (engine/model.py) with HF's forward on the real model, forward by forward.

Each request runs the oracle's schedule (128-token prefill chunks, then one-token decodes) twice in lockstep: through
HF with DynamicCache and through QwenForward with our cache, both fed HF's greedy tokens. Per forward it records
whether the last-position logits are bit-identical, the max |difference|, whether the argmax agrees and the top-2
margin. Requests: the public traces plus random prompts across the 1..768 envelope.

    python -m scripts.check_forward --inputs /content/public-inputs.json [--random 30] [--out results/runs/forward_check.json]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from engine.model import QwenForward
from engine.runner import PREFILL_CHUNK, greedy_token


def compare_request(model, ours: QwenForward, prompt: list[int], output_tokens: int, device) -> dict:
    cache = ours.new_cache(len(prompt) + output_tokens)
    hf_cache = DynamicCache()
    ids = torch.tensor(prompt, device=device)
    chunks = [ids[i:i + PREFILL_CHUNK] for i in range(0, len(prompt), PREFILL_CHUNK)]
    rec = {"prompt_len": len(prompt), "forwards": 0, "identical": 0, "argmax_agree": 0, "max_abs_diff": 0.0,
           "min_margin": float("inf"), "first_diff_forward": None}
    token = None
    for step in range(len(chunks) + output_tokens - 1):
        x = chunks[step] if step < len(chunks) else torch.tensor([token], device=device)
        hf = model(input_ids=x.unsqueeze(0), past_key_values=hf_cache, use_cache=True).logits[0, -1]
        mine = ours.forward(x, cache)
        rec["forwards"] += 1
        same = torch.equal(hf, mine)
        rec["identical"] += same
        if not same and rec["first_diff_forward"] is None:
            rec["first_diff_forward"] = step
        rec["max_abs_diff"] = max(rec["max_abs_diff"], float((hf.float() - mine.float()).abs().max()))
        if step >= len(chunks) - 1:  # forwards that produce a token
            token = greedy_token(hf)
            rec["argmax_agree"] += token == greedy_token(mine)
            top2 = torch.topk(hf.float(), 2).values
            rec["min_margin"] = min(rec["min_margin"], float(top2[0] - top2[1]))
        else:
            rec["argmax_agree"] += 1  # no token from this chunk
    return rec


def random_requests(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    edges = [1, 2, 127, 128, 129, 255, 256, 257, 640, 768]
    lengths = (edges + [rng.randint(1, 768) for _ in range(max(0, n - len(edges)))])[:n]
    return [{"request_id": f"rand{i}", "prompt_ids": [rng.randrange(151_643) for _ in range(length)],
             "output_tokens": 16} for i, length in enumerate(lengths)]


def main() -> int:
    from harness.context import environment, load_context

    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--out", default="results/runs/forward_check.json")
    args = ap.parse_args()

    ctx = load_context()
    inputs = json.loads(Path(args.inputs).read_text())
    requests = inputs["burst"] + inputs["pressure"] + random_requests(args.random)
    ours = QwenForward(ctx.target)
    results = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for r in requests:
            rec = compare_request(ctx.target, ours, r["prompt_ids"], r["output_tokens"], ctx.device)
            results[r["request_id"]] = rec
            print(f"{r['request_id']:>7} len={rec['prompt_len']:>3} identical {rec['identical']:>3}/{rec['forwards']:<3}"
                  f" argmax {rec['argmax_agree']:>3}/{rec['forwards']:<3} max|d|={rec['max_abs_diff']:.3g}"
                  f" min margin={rec['min_margin']:.3g}", flush=True)

    total = sum(r["forwards"] for r in results.values())
    identical = sum(r["identical"] for r in results.values())
    agree = sum(r["argmax_agree"] for r in results.values())
    print(f"\n{len(results)} requests, {total} forwards in {time.perf_counter() - t0:.0f} s")
    print(f"bit-identical logits: {identical}/{total}   argmax agreement: {agree}/{total}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"environment": environment(), "requests": results}, indent=1))
    print(f"wrote {args.out}")
    ok = agree == total
    print("FORWARD CHECK OK" if ok else "FORWARD CHECK: ARGMAX MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
