"""Phase 2 exactness study: which faster forward shapes reproduce the single-request (oracle) forward on this GPU.

Reference: each request alone through QwenForward (verified bit-identical to HF's forward on the T4), prefilled in
128-token chunks, then D greedy decodes. Every variant is fed the reference's tokens (teacher forcing), so its
logits can be compared with the reference forward by forward. Per variant we report:

  identical      forwards whose last-position logits are bit-identical to the reference
  argmax         forwards whose greedy token agrees
  max|d|         largest absolute logit difference
  mismatches     each token disagreement with the reference's top-2 margin at that point
  ties hit       forwards where the reference margin is 0 (exact FP16 tie) and the variant is not bit-identical

Variants:
  decode/*        batched decode of B requests: ragged (selective batching: batched linears, per-request attention)
                  with per-request or gathered LM head; padded (batched, masked attention); graph (piecewise CUDA
                  graphs, engine/graphs.py)
  fused/*         one 128-token prefill chunk of one request + B decodes of others in one forward
  prefill/*       chunks of n different requests in one forward
  prefix-reuse    KV of a shared prefix (128-token boundaries) copied from an earlier request
  lm-head-last    LM head on the last position only
  sdpa-backends   which SDPA backend reproduces the default call for each of the three attention forms

    python -m scripts.numerics_study --inputs /content/public-inputs.json [--decodes 24] [--random 30] [--tiny]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from engine.graphs import GraphedDecode
from engine.model import KVCache, QwenForward
from engine.runner import PREFILL_CHUNK, greedy_token

MAX_MISMATCHES_KEPT = 40


# ---- reference ------------------------------------------------------------------------------------------------------

@dataclass
class Ref:
    rid: str
    prompt: list[int]
    chunk_logits: list[torch.Tensor]  # last-row logits after each prefill chunk
    tokens: list[int]  # tokens[0] from the final chunk, tokens[s+1] from decode s
    decode_logits: list[torch.Tensor]  # decode s feeds tokens[s]
    cache: KVCache  # snapshot after prefill (capacity for all decodes)


def chunks_of(prompt: list[int], device) -> list[torch.Tensor]:
    ids = torch.tensor(prompt, dtype=torch.long, device=device)
    return [ids[i:i + PREFILL_CHUNK] for i in range(0, len(prompt), PREFILL_CHUNK)]


def reference(fwd: QwenForward, rid: str, prompt: list[int], decodes: int) -> Ref:
    cache = fwd.new_cache(len(prompt) + decodes + 1)
    chunk_logits = [fwd.forward(c, cache) for c in chunks_of(prompt, fwd.device)]
    snapshot = cache.clone()
    tokens, decode_logits = [greedy_token(chunk_logits[-1])], []
    for _ in range(decodes):
        logits = fwd.forward(torch.tensor([tokens[-1]], device=fwd.device), cache)
        decode_logits.append(logits)
        tokens.append(greedy_token(logits))
    return Ref(rid, prompt, chunk_logits, tokens, decode_logits, snapshot)


def margin(logits: torch.Tensor) -> float:
    top2 = torch.topk(logits.float(), 2).values
    return float(top2[0] - top2[1])


# ---- comparison bookkeeping -----------------------------------------------------------------------------------------

@dataclass
class Stats:
    forwards: int = 0
    identical: int = 0
    argmax: int = 0
    max_abs_diff: float = 0.0
    ties_hit: int = 0
    mismatches: list[dict] = field(default_factory=list)
    mismatch_count: int = 0
    notes: list[str] = field(default_factory=list)

    def add(self, ref: torch.Tensor, got: torch.Tensor, where: str) -> None:
        self.forwards += 1
        same = torch.equal(ref, got)
        self.identical += same
        if not same:
            self.max_abs_diff = max(self.max_abs_diff, float((ref.float() - got.float()).abs().max()))
            m = margin(ref)
            self.ties_hit += m == 0.0
        r_tok, g_tok = greedy_token(ref), greedy_token(got)
        if r_tok == g_tok:
            self.argmax += 1
        else:
            self.mismatch_count += 1
            if len(self.mismatches) < MAX_MISMATCHES_KEPT:
                self.mismatches.append({"where": where, "ref_token": r_tok, "got_token": g_tok,
                                        "ref_margin": margin(ref)})

    def line(self, name: str) -> str:
        n = max(self.forwards, 1)
        return (f"{name:<28} identical {self.identical:>5}/{self.forwards:<5} ({100 * self.identical / n:5.1f}%)"
                f"  argmax {self.argmax:>5}/{self.forwards:<5}  max|d|={self.max_abs_diff:<8.3g}"
                f" ties hit={self.ties_hit}")

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ---- experiments ----------------------------------------------------------------------------------------------------

def run_decode(fwd, refs: list[Ref], batch: int, mode: str, decodes: int, **kw) -> Stats:
    """Decode groups of `batch` requests together for `decodes` steps; compare every request's logits."""
    st = Stats()
    graph = GraphedDecode(fwd, batch) if mode == "graph" else None
    for g in range(0, len(refs) - batch + 1, batch):
        group = refs[g:g + batch]
        caches = [r.cache.clone() for r in group]
        for s in range(decodes):
            toks = [r.tokens[s] for r in group]
            if graph is not None:
                got = graph.step(toks, caches)
            else:
                segs = [(torch.tensor([t], device=fwd.device), c) for t, c in zip(toks, caches)]
                got = fwd.forward_ragged(segs, **kw)
            for r, out in zip(group, got):
                st.add(r.decode_logits[s], out, f"{r.rid}@decode{s}")
    del graph
    return st


def run_fused(fwd, refs: list[Ref], decoders: int, decodes: int) -> Stats:
    """One request prefills chunk by chunk while `decoders` other requests decode in the same forward."""
    st = Stats()
    long = [r for r in refs if len(r.prompt) > PREFILL_CHUNK]
    for t, p in enumerate(long[:6]):
        others = [r for r in refs if r is not p]
        start = t * decoders % len(others)
        group = (others + others)[start:start + decoders]
        caches = [r.cache.clone() for r in group]
        p_cache = fwd.new_cache(len(p.prompt) + 1)
        for s, chunk in enumerate(chunks_of(p.prompt, fwd.device)):
            if s >= decodes:
                break
            segs = [(chunk, p_cache)] + [(torch.tensor([r.tokens[s]], device=fwd.device), c)
                                         for r, c in zip(group, caches)]
            got = fwd.forward_ragged(segs)
            st.add(p.chunk_logits[s], got[0], f"{p.rid}@chunk{s}")
            for r, out in zip(group, got[1:]):
                st.add(r.decode_logits[s], out, f"{r.rid}@decode{s}+chunk")
    return st


def run_batched_prefill(fwd, refs: list[Ref], n: int) -> Stats:
    """Prefill n requests together: each forward holds the next chunk of every request still prefilling."""
    st = Stats()
    for g in range(0, len(refs) - n + 1, n):
        group = refs[g:g + n]
        caches = [fwd.new_cache(len(r.prompt) + 1) for r in group]
        pending = [chunks_of(r.prompt, fwd.device) for r in group]
        for s in range(max(len(p) for p in pending)):
            live = [j for j in range(n) if s < len(pending[j])]
            got = fwd.forward_ragged([(pending[j][s], caches[j]) for j in live])
            for j, out in zip(live, got):
                st.add(group[j].chunk_logits[s], out, f"{group[j].rid}@chunk{s}+batch{len(live)}")
    return st


def run_prefix_reuse(fwd, refs: list[Ref], decodes: int) -> Stats:
    """For each later request sharing >= 128 prompt tokens with an earlier one, reuse the earlier KV at the
    largest shared 128-token boundary and compare the rest of prefill and the decodes with a fresh run."""
    st = Stats()
    pairs = 0
    for bi, b in enumerate(refs):
        best = None
        for a in refs[:bi]:
            common = 0
            for x, y in zip(a.prompt, b.prompt):
                if x != y:
                    break
                common += 1
            boundary = common // PREFILL_CHUNK * PREFILL_CHUNK
            if boundary and (best is None or boundary > best[1]):
                best = (a, boundary)
        if best is None:
            continue
        a, boundary = best
        pairs += 1
        b_chunks = chunks_of(b.prompt, fwd.device)
        done = boundary // PREFILL_CHUNK  # chunks of b covered by the reused KV
        if done == len(b_chunks):  # whole prompt shared: first token comes from a's logits at that boundary
            st.add(b.chunk_logits[-1], a.chunk_logits[done - 1], f"{b.rid}<-{a.rid}@boundary{boundary}")
        cache = a.cache.clone(capacity=len(b.prompt) + decodes + 1, length=boundary)
        for s in range(done, len(b_chunks)):
            st.add(b.chunk_logits[s], fwd.forward(b_chunks[s], cache), f"{b.rid}<-{a.rid}@chunk{s}")
        for s in range(decodes):
            out = fwd.forward(torch.tensor([b.tokens[s]], device=fwd.device), cache)
            st.add(b.decode_logits[s], out, f"{b.rid}<-{a.rid}@decode{s}")
    st.notes.append(f"{pairs} requests reused a prefix")
    return st


def run_lm_head_last(fwd, refs: list[Ref]) -> Stats:
    st = Stats()
    for r in refs:
        cache = fwd.new_cache(len(r.prompt))
        for s, chunk in enumerate(chunks_of(r.prompt, fwd.device)):
            st.add(r.chunk_logits[s], fwd.forward(chunk, cache, last_only=True), f"{r.rid}@chunk{s}")
    return st


def probe_sdpa_backends(fwd, refs: list[Ref]) -> dict:
    """For each attention call form, which single SDPA backend runs and whether it equals the default choice."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    r = max(refs, key=lambda x: len(x.prompt))
    c = r.cache
    heads, d, dev, dt = fwd.groups * fwd.kv_heads, fwd.head_dim, fwd.device, fwd.dtype
    gen = torch.Generator(device="cpu").manual_seed(0)
    k_all, v_all = c.k[5][:, :, :c.length], c.v[5][:, :, :c.length]
    off = max(PREFILL_CHUNK, (c.length - PREFILL_CHUNK) // PREFILL_CHUNK * PREFILL_CHUNK)
    t = min(PREFILL_CHUNK, c.length - off) if c.length > PREFILL_CHUNK else 0

    def q_of(n):
        return torch.randn(1, n, heads, d, generator=gen).to(dev, dt).transpose(1, 2)

    forms = {
        "decode": (q_of(1), k_all, v_all, dict(is_causal=False, enable_gqa=True)),
        "first_chunk": (q_of(PREFILL_CHUNK), k_all[:, :, :PREFILL_CHUNK], v_all[:, :, :PREFILL_CHUNK],
                        dict(is_causal=True, enable_gqa=True)),
    }
    if t:
        q_pos = torch.arange(t, device=dev) + off
        mask = (torch.arange(off + t, device=dev)[None, :] <= q_pos[:, None]).view(1, 1, t, off + t)
        forms["later_chunk"] = (q_of(t), repeat_kv(k_all[:, :, :off + t], fwd.groups),
                                repeat_kv(v_all[:, :, :off + t], fwd.groups), dict(attn_mask=mask, is_causal=False))
    out = {}
    for name, (q, k, v, kw) in forms.items():
        default = F.scaled_dot_product_attention(q, k, v, scale=fwd.scaling, **kw)
        res = {}
        for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                   SDPBackend.MATH):
            try:
                with sdpa_kernel([be]):
                    o = F.scaled_dot_product_attention(q, k, v, scale=fwd.scaling, **kw)
                res[be.name] = "equal to default" if torch.equal(o, default) else "runs, differs"
            except RuntimeError as exc:
                res[be.name] = f"unavailable ({str(exc).splitlines()[0][:60]})"
        out[name] = res
    return out


# ---- workload -------------------------------------------------------------------------------------------------------

def study_requests(inputs: dict | None, n_random: int, seed: int = 0) -> list[tuple[str, list[int]]]:
    reqs = []
    if inputs:
        reqs += [(r["request_id"], r["prompt_ids"]) for r in inputs["burst"] + inputs["pressure"]]
    rng = random.Random(seed)
    edges = [1, 2, 127, 128, 129, 255, 256, 257, 640, 768]
    lengths = (edges + [rng.randint(1, 768) for _ in range(max(0, n_random - len(edges)))])[:n_random]
    rand = [[rng.randrange(151_643) for _ in range(n)] for n in lengths]
    reqs += [(f"rand{i}", p) for i, p in enumerate(rand)]
    # shared-prefix requests built from the random ones (exact repeat, aligned and unaligned shared lengths)
    base = [p for p in rand if len(p) >= 300][:4]
    for i, p in enumerate(base):
        cut = [len(p), 128, 256, 300][i % 4]
        tail = [rng.randrange(151_643) for _ in range(rng.randint(0, 200))] if cut < len(p) else []
        reqs.append((f"share{i}", p[:cut] + tail))
    return reqs


# ---- main -----------------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs")
    ap.add_argument("--decodes", type=int, default=24)
    ap.add_argument("--random", type=int, default=30)
    ap.add_argument("--out", default="results/runs/numerics_study.json")
    ap.add_argument("--tiny", action="store_true", help="CPU tiny model (logic check only; no CUDA graphs)")
    args = ap.parse_args()

    if args.tiny:
        from harness.tiny import tiny_context
        ctx = tiny_context(dtype=torch.float16)
        env = {"gpu": "cpu-tiny"}
    else:
        from harness.context import environment, load_context
        ctx = load_context()
        env = environment()
    inputs = json.loads(Path(args.inputs).read_text()) if args.inputs else None
    fwd = QwenForward(ctx.target)
    cuda = fwd.device.type == "cuda"
    results: dict = {"environment": env, "decodes": args.decodes, "experiments": {}}

    def record(name: str, st: Stats, t0: float) -> None:
        results["experiments"][name] = st.to_json()
        print(st.line(name) + f"  [{time.perf_counter() - t0:.0f} s]" + "".join(f"  {n}" for n in st.notes),
              flush=True)

    with torch.inference_mode():
        t0 = time.perf_counter()
        refs = [reference(fwd, rid, p, args.decodes) for rid, p in study_requests(inputs, args.random)]
        print(f"reference: {len(refs)} requests in {time.perf_counter() - t0:.0f} s", flush=True)
        results["reference_min_margins"] = {r.rid: min(map(margin, r.decode_logits + r.chunk_logits[-1:]))
                                            for r in refs}

        if cuda:
            results["sdpa_backends"] = probe_sdpa_backends(fwd, refs)
            for form, res in results["sdpa_backends"].items():
                print(f"sdpa {form:<12} " + "  ".join(f"{k}: {v}" for k, v in res.items()), flush=True)

        cap = max(len(r.prompt) for r in refs) + args.decodes + 1  # a graph-friendly fixed attention length
        experiments = [("decode/ragged B=1", lambda: run_decode(fwd, refs, 1, "ragged", args.decodes))]
        for b in (2, 4, 8):
            experiments.append((f"decode/ragged B={b}", lambda b=b: run_decode(fwd, refs, b, "ragged", args.decodes)))
        experiments += [
            ("decode/ragged-gathered B=8",
             lambda: run_decode(fwd, refs, 8, "ragged", args.decodes, head="gathered")),
            ("decode/padded B=1 to cap",
             lambda: run_decode(fwd, refs, 1, "padded", args.decodes, attn="padded", pad_to=cap)),
            ("decode/padded B=8", lambda: run_decode(fwd, refs, 8, "padded", args.decodes, attn="padded")),
        ]
        for b in (1, 2, 4, 8):
            experiments.append((f"decode/graph B={b}", lambda b=b: run_decode(fwd, refs, b, "graph", args.decodes)))
        for b in (1, 4, 7):
            experiments.append((f"fused/chunk+{b} decodes", lambda b=b: run_fused(fwd, refs, b, args.decodes)))
        for n in (2, 4):
            experiments.append((f"prefill/{n} chunks batched", lambda n=n: run_batched_prefill(fwd, refs, n)))
        experiments += [
            ("prefix-reuse", lambda: run_prefix_reuse(fwd, refs, args.decodes)),
            ("lm-head-last", lambda: run_lm_head_last(fwd, refs)),
        ]
        for name, fn in experiments:
            if not cuda and name.startswith("decode/graph"):
                continue
            t0 = time.perf_counter()
            try:
                record(name, fn(), t0)
            except Exception as exc:  # keep going: one broken variant should not lose the rest of the study
                results["experiments"][name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"{name:<28} ERROR {type(exc).__name__}: {exc}", flush=True)
            if cuda:
                torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}\nNUMERICS STUDY DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
