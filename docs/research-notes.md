# Research notes

What we took from the references in `../Refrences/` (see PHASES.md → References) and how it applies to our
setting: **1 T4 (sm75, FP16, no FlashAttention 2, no bf16), Qwen2.5-1.5B, ≤ 8 active requests, prompts ≤ 768,
outputs ≤ 64, and token-exact greedy output against a single-request, 128-chunk oracle.**

Model facts that drive cost: 28 layers, hidden 1536, 12 query heads / **2 KV heads** (GQA), head_dim 128.
KV per token = 28 × 2 × 2 × 128 × 2 B ≈ **28 KiB**, so a full 768 + 64 request is ≈ 23 MiB. Memory is not our
constraint; time per step is.

---

## Sarathi-Serve (paper + `sarathi-serve/sarathi/core/scheduler/sarathi_scheduler.py`)

- **Problem it names:** *generation stalls*. Prefill-prioritizing schedulers (vLLM, Orca) run a long prefill
  between two decodes of a running stream, so that stream's time-between-tokens (TBT) spikes. This is exactly
  our Pressure metric (worst gap of a steady stream).
- **Chunked prefill:** split a prompt into chunks processed over several iterations.
- **Stall-free batching (Algorithm 3):** each iteration has a **token budget τ**.
  1. Add one token for every running decode.
  2. Add a chunk for in-progress prefills: `chunk = min(τ − tokens_so_far, remaining_prompt)`.
  3. Admit new requests only while budget remains.
  The code does the same: decodes first, then `_get_seq_next_num_prefill_tokens(seq, num_batched_tokens)`.
- **Choosing τ (§4.3):** profile step latency vs number of tokens once on the target hardware, then pick the
  largest τ whose step time keeps TBT within target. Smaller τ means more chunks and fixed overhead (kernel
  launches, re-reading earlier chunks' KV). **Tile quantization:** chunk 257 was 32 % slower than 256, so keep
  chunk sizes at multiples of the tile size.
- **Key observation (Takeaway 2):** decode batches are memory-bound, so prefill tokens can ride along nearly free
  up to a point. On a T4 (≈ 320 GB/s, ≈ 3 GB of FP16 weights) one forward costs at least ≈ 10 ms however few
  tokens it has, so **fewer, fuller forwards** is where time is saved.
- **Caveat for us:** Sarathi mixes decodes and prefill chunks of several requests in **one** forward. Whether
  that keeps our tokens exact is a Phase 2 question. If not, we can keep the *budget idea* (bounded prefill work
  between two decode rounds) with separate forwards.

## ORCA (paper)

- **Iteration-level scheduling:** the scheduler decides per model iteration, so requests join and leave a batch
  every step (continuous batching). Our `step()` contract already works this way.
- **Selective batching:** batch the token-wise ops (linear layers, MLP, norms) across requests by flattening
  tokens, but run **attention per request**, because each request has a different length and KV. This is the
  natural design for exactness experiments: attention shapes per request stay identical to the oracle, and only
  the linear layers see a different number of rows.
- Recommends smaller batches to limit latency spikes, but that costs throughput. Sarathi's budget is the fix.

## FastServe (paper)

- **Head-of-line blocking:** under FCFS, queueing delay can be up to 90 % of latency when long jobs block
  short ones. This is our Burst problem: with an 8-request cap, requests 9+ wait for a slot.
- **Skip-join MLFQ:** preempt at token granularity; a new job joins a priority queue chosen from its
  first-token cost (prompt length) instead of always entering the top.
- **Our advantage:** FastServe guesses output length. **We are told `output_tokens` and the prompt length on
  arrival**, so we can compute each request's remaining work exactly (shortest-remaining-work ordering). The
  brief allows scheduling on the arrived request's own fields, queue state and cache state.
- **Caution:** preemption that keeps a request's KV while it is paused may still count as "active" under the
  8-request cap. Clarify with organizers before relying on it.

## vLLM / PagedAttention (paper)

- Paged KV blocks with block tables to remove fragmentation, plus **prefix sharing** via block hashes.
- Memory is not our bottleneck, so paging itself buys little. **Prefix sharing is the part that matters (next
  section).**

## Public workloads share prefixes heavily

Prompts are built per `topic` by repeating and truncating one token sequence, so **requests with the same
topic share a prefix**:

| Trace | Request | Shares with | Relationship |
|---|---|---|---|
| Burst | b8 (topic 0, 128) | b0 (topic 0, 128) | **identical prompt** |
| Burst | b9 (topic 1, 256) | b1 (topic 1, 512) | first 256 tokens identical |
| Burst | b10 (topic 2, 512) | b2 (topic 2, 512) | **identical prompt** |
| Burst | b11 (topic 3, 128) | b3 (topic 3, 256) | first 128 tokens identical |
| Pressure | p2–p5 (768) | s0–s3 (128, steady) | each long prompt starts with a steady stream's prompt |

The private envelope also says prompts may repeat, share prefixes or nearly match. **Prefix KV reuse at
128-token boundaries should be exact.** The oracle prefills `[0:128), [128:256), …` one request at a time, and
causal attention means a chunk's KV depends only on the tokens up to it. If an earlier request computed the same
leading chunks with the same single-request shapes, those KV entries (and the last-row logits at each boundary)
are the same bits. This still needs confirming in Phase 2. It cuts both TTFT (Burst) and prefill work competing
with decodes (Pressure). Reuse must be limited to the current replay (fresh state per `make_engine`).

## `scheduler` repo (GuyOnWifi; no licence, so ideas only)

- A useful map of what each optimization buys (README tables, Qwen3-0.6B on an RTX 3060):
  KV cache gives the big win; continuous batching cuts TTFT about 40×; chunked prefill cuts prefill-step time but
  raises p99 decode step (12.8 → 49 ms) when chunks land in decode steps; **CUDA graphs cut decode step
  9.4 → 6.7 ms**; prefix caching cut shared-prefix TTFT 47 → 18 ms.
- `engine.py` `schedule()`: decodes first, then prefill tokens fill `tok_budget` (Sarathi-style), with packed
  (ragged) inputs, paged KV and hash-chained prefix blocks (`hash((prev_hash, tuple(block_tokens)))`).
- **Do not copy:**
  - The overlap scheduler (`rung-09`) emits step N's tokens during step N+1. Our contract says emit as soon as
    host-ready, and this also adds latency to the gap.
  - `bench/metrics.py` uses linearly interpolated percentiles; **we must use nearest rank** (`ceil(0.95·n)`).
  - `bench/driver.py` timestamps after `step()` returns; we timestamp inside `emit`.
  - FlashInfer and FlashAttention kernels do not run on sm75 and would change numerics anyway.

## Exactness-safe vs exactness-risky ideas (to be confirmed in Phase 2)

| Idea | Expected effect on exactness | Why |
|---|---|---|
| CUDA graphs over an identical-shape forward | likely safe | Same kernels and shapes replayed; less CPU launch overhead |
| Prefix KV reuse at 128 boundaries (single-request forwards) | likely safe | Same tokens, positions and shapes as the oracle's chunks |
| Reordering / admission policy (which request runs when) | safe | Changes timing, not math |
| Batched decode (M = N rows in linear layers) | **unknown** | cuBLAS may pick different kernels or split-K for different M |
| Static, pre-sized KV cache with masked attention | **unknown** | Reduction length over masked keys may change rounding |
| Prefill chunks ≠ 128 or fused prefill + decode forward | **unknown / risky** | Different shapes than the oracle's |
| Speculative multi-token verification | **risky** | k-token verify forward ≠ k one-token decodes |
