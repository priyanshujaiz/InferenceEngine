# Raw runs cited in the report

Each file is the raw output of one script in this repository, run at the frozen settings (T4 unless the name says 4060).

| file | script | report section |
|---|---|---|
| `2026-12-21-final-suite-t4.json` | `python -m scripts.run_suite --inputs public-inputs.json --trials 3` | 3.3, 4.1–4.3 (engine counters, `p_syn2`, `b_syn2`) |
| `2026-12-21-final-flags-4060.json` | `python -m scripts.run_suite --only p_syn2 p_20x768_at_trigger --trials 3` (RTX 4060) | 4.2 |
| `2026-12-20-robustness-t4.json` | `python -m scripts.robustness` | 2.2 (fresh state across `make_engine`) |
| `2026-12-19-prefill-graph-study-t4.json`, `…-idle-t4.json` | `scripts/prefill_graph_study.py` (warm, and after 2 s idle) | 2.3, 4.3 |
| `numerics_study.json` | `scripts/numerics_study.py` | 2.3, 4.4 batching |
| `2026-12-11-overlap-t4.json` | `scripts/overlap_study.py` | 4.4 overlap |
| `2026-12-13-chunks-study-t4.json` | `scripts/chunks_study.py` | 4.4 concurrent chunks |
| `2026-12-09-streams-t4.json` | `scripts/streams_study.py` | 4.4 full-step graphs |
| `2026-12-19-spec-study-4060.json` | `scripts/spec_study.py` (RTX 4060) | 4.4 speculation |
