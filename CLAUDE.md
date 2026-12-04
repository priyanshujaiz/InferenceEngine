# CLAUDE.md

Project: **Drafts on Two Clocks**, an LLM inference engine challenge (Qwen2.5-1.5B FP16 on one Colab T4).
Rules: [problem-statement.md](problem-statement.md), scoring: [evaluation.md](evaluation.md).

## Start every session by reading
1. [PHASES.md](PHASES.md): status board, current phase, its tasks and exit gate, and the progress log.
2. `docs/` (once it exists): research notes, numerics decision, design.
3. `git log --oneline -20` for what was done most recently.
4. For the current phase, the matching row of "Which reference to use in which phase" in PHASES.md.
   References (papers + code) are outside the repo in `../Refrences/`. Use them for ideas; `scheduler` has
   no licence, so don't copy its code; credit anything reused from Apache-2.0 `sarathi-serve`.

## Hard rules
- Greedy output must match the oracle exactly (128-token prefill chunks, one-token decode, lowest-ID tie-break,
  EOS is an ordinary token, exactly `output_tokens` per request). Verify every optimization token for token.
- Pinned stack: torch 2.12.0+cu126, transformers 5.15.1, target revision 8faed761d45a263340a0528343f099c05c9a4323.
- Never use request IDs, release patterns or practice-trace shapes to make decisions.
- Individual competition, deadline 2026-12-20. The report must be written by the user. Claude may review it but does not write the narrative.

## Conventions
- Branch per phase or sub-task; one commit per completed sub-task; conventional commit messages.
- At the end of a session, update the PHASES.md status board, checkboxes and progress log.
