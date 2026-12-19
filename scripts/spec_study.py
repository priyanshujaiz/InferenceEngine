"""Phase 5: n-gram speculative verification, go/no-go study (no engine change).

Greedy outputs depend only on the prompt, so speculation can only be used if every committed token equals the oracle's
M = 1 decode. This study measures, on varied prompt types:

A. Oracle path: chunked prefill + one-token graph decodes (bit-identical to the oracle), 64 tokens per prompt; the
   top-1 / top-2 margin of every decode's logits.
B. Hit rate of prompt-lookup drafting (last n = 3, 2, 1 tokens of the request's own prompt + output, most recent
   earlier match, propose the next k tokens): next-token hit rate, and tokens per verify step for k = 1, 2, 4, 8
   (accepted drafts + the verify pass's own token), simulated against the oracle tokens.
C. Drift of a verify pass (one forward over T = k + 1 tokens: the last committed token + k drafts, the oracle's chunk
   form) against the oracle's M = 1 logits for the same positions, with the drafts set to the oracle tokens (all
   accepted, the best case):
   clean  the pass runs on the oracle's KV (drift of one pass)
   chain  the KV is built only by verify passes (accumulated drift: what the engine's state becomes)
   per row: max |logit difference|, argmax flips vs the oracle token, KV difference; positions whose oracle margin is
   at or below the largest drift seen (a margin guard would have to fall back there).
D. Cost: one graph decode (M = 1) vs a verify forward of T = 2, 3, 5, 9 tokens at a ~400-token offset, eager and through
   the prefill-chunk graphs; CUDA-event medians, interleaved.

    python -m scripts.spec_study [--inputs public-inputs.json] [--random 10] [--out results/runs/spec_study.json]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from engine.runner import PREFILL_CHUNK
from engine.runtime import get_runtime
from scripts.graph_study import sm_clock

OUTPUT = 64
KS = (1, 2, 4, 8)
VERIFY_TS = (2, 3, 5)  # k = 1, 2, 4

TEXTS = {
    "code": '''import json
from pathlib import Path


def load_config(path: str) -> dict:
    """Load a JSON config file and fill in defaults."""
    data = json.loads(Path(path).read_text())
    data.setdefault("batch_size", 32)
    data.setdefault("learning_rate", 3e-4)
    return data


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.step = 0

    def train_epoch(self, loader):
        for batch in loader:
''',
    "json": '''{"users": [{"id": 1, "name": "Alice", "email": "alice@example.com", "roles": ["admin", "editor"]},
{"id": 2, "name": "Bob", "email": "bob@example.com", "roles": ["viewer"]},
{"id": 3, "name": "Carol", "email": "carol@example.com", "roles": ["editor"]},
{"id": 4, "name": "Dave", "email": "dave@example.com", "roles": [''',
    "list": "Shopping list for the week:\n1. Milk\n2. Eggs\n3. Bread\n4. Apples\n5. Rice\n6. Chicken\n7. Tomatoes\n8.",
    "prose": ("The old lighthouse stood at the edge of the cliff, its white paint peeling after decades of storms. "
              "Every evening the keeper climbed the spiral staircase, one hundred and twelve steps, to light the lamp. "
              "On the night the fog rolled in thicker than anyone could remember, he noticed a small boat drifting"),
    "qa": ("Question: What is the capital of France?\nAnswer: Paris.\n\nQuestion: What is the largest planet in the "
           "solar system?\nAnswer: Jupiter.\n\nQuestion: Who wrote Romeo and Juliet?\nAnswer:"),
    "math": "Solve step by step.\n12 * 7 = 84\n84 + 16 = 100\n100 / 4 = 25\nNow compute 25 * 3 + 17 - 9 =",
    "dialogue": ("User: Hi, can you help me plan a trip to Japan?\nAssistant: Of course! How many days will you be "
                 "there, and which cities interest you?\nUser: About ten days, mostly Tokyo and Kyoto.\nAssistant:"),
    "repetitive": "row row row your boat, gently down the stream. " * 6,
    "chinese": "人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。该领域的研究包括",
    "table": "| name | age | city |\n|---|---|---|\n| Ann | 34 | Oslo |\n| Ben | 29 | Rome |\n| Cat | 41 | Lima |\n|",
}


def draft(context: list[int], k: int) -> list[int]:
    """Prompt-lookup drafting: the most recent earlier occurrence of the last n tokens (n = 3, 2, 1); the k tokens
    that followed it."""
    for n in (3, 2, 1):
        if len(context) <= n:
            continue
        tail = context[-n:]
        for s in range(len(context) - n - 1, -1, -1):
            if context[s:s + n] == tail:
                return context[s + n:s + n + k]
    return []


def simulate(context: list[int], out: list[int], k: int) -> tuple[int, int, int]:
    """(verify steps, tokens produced, steps with a correct first draft) to produce out[1:] (out[0] is the prefill's)."""
    i, steps, first_hits = 0, 0, 0
    while i < len(out) - 1:
        d = draft(context + out[:i + 1], k)
        m = 0
        while m < len(d) and i + 1 + m < len(out) and d[m] == out[i + 1 + m]:
            m += 1
        first_hits += m > 0
        steps += 1
        i += m + 1
    return steps, len(out) - 1, first_hits


def margin(logits: torch.Tensor) -> float:
    top = torch.topk(logits.float(), 2).values
    return float(top[0] - top[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--random", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", default="results/runs/spec_study.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from harness.context import TARGET, TARGET_REVISION, environment, load_context
    ctx = load_context()
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    rt = get_runtime(ctx.target, ctx.max_active)
    fwd, dev, dec = rt.fwd, rt.fwd.device, rt.decoders[0]
    chunk_graphs = rt.chunk_graphs()

    prompts: list[tuple[str, list[int]]] = []
    if Path(args.inputs).exists():
        pub = json.loads(Path(args.inputs).read_text())
        for fam, reqs in pub.items():
            seen = set()
            for r in reqs:
                key = tuple(r["prompt_ids"])
                if key not in seen:
                    seen.add(key)
                    prompts.append((f"public_{fam}", list(r["prompt_ids"])))
    for name, text in TEXTS.items():
        prompts.append((name, tok(text)["input_ids"]))
    rng = random.Random(7)
    for _ in range(args.random):
        prompts.append(("random_ids", [rng.randrange(ctx.eos_id) for _ in range(rng.choice([16, 64, 200, 500, 768]))]))
    prompts += [("repeat_token", [17] * 32), ("repeat_token", [21] * 160)]

    res: dict = {"environment": environment(), "clock_before": sm_clock(), "prompts": len(prompts)}
    hits = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # type -> k -> [steps, tokens, first hits]
    drift = {m: {t: {"max_abs": [], "rows": 0, "flips": 0, "identical_rows": 0, "kv_max_abs": 0.0}
                 for t in VERIFY_TS} for m in ("clean", "chain")}
    pos_margins: list[float] = []  # oracle margin of every decode position
    pos_drift: dict = {m: {t: [] for t in VERIFY_TS} for m in ("clean", "chain")}  # (margin, |diff|) per row
    flip_cases = []

    with torch.inference_mode():
        for n, (kind, ids) in enumerate(prompts):
            p = torch.tensor(ids, device=dev)
            cap = len(ids) + OUTPUT + 16
            cache = fwd.new_cache(cap)
            for s in range(0, len(ids), PREFILL_CHUNK):
                logits = fwd.forward(p[s:s + PREFILL_CHUNK], cache)
            prefill_len = len(ids)
            out = [int(torch.argmax(logits))]
            oracle_logits = []  # oracle_logits[j]: decode feeding out[j], predicts out[j + 1]
            for j in range(OUTPUT - 1):
                lg = dec.step([out[-1]], [cache])[0]
                oracle_logits.append(lg)
                out.append(int(torch.argmax(lg)))
                pos_margins.append(margin(lg))
            for k in KS:
                st = simulate(ids, out, k)
                h = hits[kind][k]
                h[0] += st[0]; h[1] += st[1]; h[2] += st[2]

            for t in VERIFY_TS:
                # clean: each verify pass on the oracle's KV
                for start in range(0, OUTPUT - 1 - (t - 1), t):
                    c = cache.clone(capacity=cap, length=prefill_len + start)
                    rows = fwd.forward(torch.tensor(out[start:start + t], device=dev), c, all_rows=True)
                    for j in range(t):
                        ref = oracle_logits[start + j]
                        d = float((rows[j].float() - ref.float()).abs().max())
                        rec = drift["clean"][t]
                        rec["max_abs"].append(d); rec["rows"] += 1
                        rec["identical_rows"] += torch.equal(rows[j], ref)
                        flip = int(torch.argmax(rows[j])) != out[start + j + 1]
                        rec["flips"] += flip
                        pos_drift["clean"][t].append((margin(ref), d))
                        if flip:
                            flip_cases.append(("clean", t, kind, n, start + j, margin(ref), d))
                    kv = max(float((a[:, :, prefill_len + start:prefill_len + start + t].float()
                                    - b[:, :, prefill_len + start:prefill_len + start + t].float()).abs().max())
                             for a, b in zip(c.k + c.v, cache.k + cache.v))
                    drift["clean"][t]["kv_max_abs"] = max(drift["clean"][t]["kv_max_abs"], kv)
                # chain: KV built only by verify passes
                c = cache.clone(capacity=cap, length=prefill_len)
                for start in range(0, OUTPUT - 1 - (t - 1), t):
                    rows = fwd.forward(torch.tensor(out[start:start + t], device=dev), c, all_rows=True)
                    for j in range(t):
                        ref = oracle_logits[start + j]
                        d = float((rows[j].float() - ref.float()).abs().max())
                        rec = drift["chain"][t]
                        rec["max_abs"].append(d); rec["rows"] += 1
                        rec["identical_rows"] += torch.equal(rows[j], ref)
                        flip = int(torch.argmax(rows[j])) != out[start + j + 1]
                        rec["flips"] += flip
                        pos_drift["chain"][t].append((margin(ref), d))
                        if flip:
                            flip_cases.append(("chain", t, kind, n, start + j, margin(ref), d))
                end = c.length
                drift["chain"][t]["kv_max_abs"] = max(drift["chain"][t]["kv_max_abs"], max(
                    float((a[:, :, prefill_len:end].float() - b[:, :, prefill_len:end].float()).abs().max())
                    for a, b in zip(c.k + c.v, cache.k + cache.v)))
            del oracle_logits
            if (n + 1) % 10 == 0:
                print(f"  {n + 1}/{len(prompts)} prompts", flush=True)

        # D. cost
        ids = [rng.randrange(ctx.eos_id) for _ in range(400)]
        p = torch.tensor(ids, device=dev)
        base = fwd.new_cache(420)
        for s in range(0, 400, PREFILL_CHUNK):
            fwd.forward(p[s:s + PREFILL_CHUNK], base)
        paths = ["decode graph M=1"] + [f"verify eager T={t}" for t in (2, 3, 5, 9)] + \
                [f"verify graphs T={t}" for t in (2, 3, 5, 9)]
        times = {x: [] for x in paths}
        work = base.clone(capacity=420)
        x9 = torch.tensor(ids[:9], device=dev)
        for r in range(args.rounds + 3):
            for path in (paths if r % 2 == 0 else paths[::-1]):
                work.length = 400
                torch.cuda.synchronize(dev)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                if path.startswith("decode"):
                    dec.step([ids[0]], [work])
                else:
                    t = int(path.split("T=")[1])
                    (fwd.forward if "eager" in path else chunk_graphs.forward)(x9[:t], work)
                e1.record()
                torch.cuda.synchronize(dev)
                if r >= 3:
                    times[path].append(e0.elapsed_time(e1))
        cost = {x: statistics.median(v) for x, v in times.items()}

    # summaries
    res["hit_rate"] = {}
    for kind, per_k in hits.items():
        res["hit_rate"][kind] = {k: {"tokens_per_step": v[1] / v[0], "first_draft_hit": v[2] / v[0]}
                                 for k, v in per_k.items()}
    all_k = {k: [sum(hits[kd][k][i] for kd in hits) for i in range(3)] for k in KS}
    res["hit_rate"]["ALL"] = {k: {"tokens_per_step": v[1] / v[0], "first_draft_hit": v[2] / v[0]} for k, v in all_k.items()}
    res["drift"] = {}
    for m, per_t in drift.items():
        res["drift"][m] = {}
        for t, v in per_t.items():
            worst = max(v["max_abs"])
            unsafe = sum(1 for mg, _ in pos_drift[m][t] if mg <= worst)
            res["drift"][m][t] = {"rows": v["rows"], "identical_rows": v["identical_rows"], "flips": v["flips"],
                                  "max_abs_logit_diff": worst, "median_abs_logit_diff": statistics.median(v["max_abs"]),
                                  "kv_max_abs_diff": v["kv_max_abs"],
                                  "rows_with_margin_le_max_drift": unsafe, "unsafe_fraction": unsafe / v["rows"]}
    res["margins"] = {"positions": len(pos_margins), "exact_ties": sum(m == 0 for m in pos_margins),
                      "le_0.05": sum(m <= 0.05 for m in pos_margins), "le_0.1": sum(m <= 0.1 for m in pos_margins),
                      "le_0.25": sum(m <= 0.25 for m in pos_margins), "le_0.5": sum(m <= 0.5 for m in pos_margins),
                      "median": statistics.median(pos_margins)}
    res["flip_cases"] = flip_cases[:100]
    res["cost_ms"] = cost
    res["clock_after"] = sm_clock()

    print("\nB. prompt-lookup drafting: tokens per verify step (first-draft hit rate)")
    print(f"{'type':<16}" + "".join(f"{'k=' + str(k):>16}" for k in KS))
    for kind, per_k in res["hit_rate"].items():
        print(f"{kind:<16}" + "".join(f"{per_k[k]['tokens_per_step']:>9.2f} ({per_k[k]['first_draft_hit']:.2f})"
                                      for k in KS))
    print(f"\nA. oracle margins over {len(pos_margins)} decode positions: exact ties {res['margins']['exact_ties']}, "
          f"<=0.05 {res['margins']['le_0.05']}, <=0.1 {res['margins']['le_0.1']}, <=0.25 {res['margins']['le_0.25']}, "
          f"<=0.5 {res['margins']['le_0.5']}, median {res['margins']['median']:.2f}")
    print("\nC. verify pass vs oracle M=1 (drafts = oracle tokens)")
    for m, per_t in res["drift"].items():
        for t, v in per_t.items():
            print(f"  {m:<5} T={t}: rows {v['rows']}, bit-identical {v['identical_rows']}, flips {v['flips']}, "
                  f"max |dlogit| {v['max_abs_logit_diff']:.4f} (median {v['median_abs_logit_diff']:.4f}), "
                  f"KV max |d| {v['kv_max_abs_diff']:.4f}, margin <= max drift: {v['rows_with_margin_le_max_drift']} "
                  f"({100 * v['unsafe_fraction']:.1f} %)")
    print("\nD. cost (CUDA-event medians, ms)")
    for x, v in cost.items():
        print(f"  {x:<20} {v:7.2f}  ({v / cost['decode graph M=1']:.2f} x decode)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")
    print("SPEC STUDY DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
