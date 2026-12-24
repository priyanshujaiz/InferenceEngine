"""Practice replay driver following the participant brief's driver contract.

- Before each `step`, pass all due arrivals in scheduled-time order (fixture order on ties), without `steady`.
- Pressure: non-steady requests are held back until the first 4th-token commit of any steady stream (the trigger);
  their fixture offsets then become absolute times (trigger + offset).
- Timestamp every commit inside the `emit` callback with a host monotonic clock (ms from replay start).
- If no released work is outstanding, wait until the next release.
- Stop after the step that completes every request's token budget; a replay that is still running at the
  deadline, or whose last step ends after it, fails with TimeoutError.
- Contract checks on every emit: known and released request, Python int token, at most `output_tokens` commits,
  at most 8 commits per request per `step` call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

MAX_COMMITS_PER_STEP = 8
DEADLINE_MS = 90_000.0
TRIGGER_TOKEN = 4

WARMUP_REQUESTS = [
    {"request_id": "warmup-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warmup-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


class ContractViolation(Exception):
    """The engine broke the streaming contract."""


@dataclass
class Trial:
    """Raw record of one replay, in the shape results/practice.json needs."""

    token_ids: dict[str, list[int]] = field(default_factory=dict)
    scheduled_arrival_ms: dict[str, float] = field(default_factory=dict)
    commit_ms: dict[str, list[float]] = field(default_factory=dict)
    peak_allocated_mib: float | None = None
    steps: int = 0
    step_ms: list[tuple[float, float]] = field(default_factory=list)  # (start, end) of every step, replay clock
    engine_steps: list[dict] | None = None  # the engine's own per-step counters, if it keeps them
    engine_requests: dict[str, dict] | None = None  # the engine's own per-request record (e.g. reuse), if it keeps one
    trigger_ms: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def replay(
    engine,
    requests: list[dict],
    *,
    pressure: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    deadline_ms: float = DEADLINE_MS,
) -> Trial:
    """Replay `requests` (fixture dicts, optionally with `steady`) against `engine` and record every commit.

    For Burst every request is released at its `arrival_ms`. For Pressure, steady requests are released at their
    `arrival_ms` and every other request's `arrival_ms` is an offset from the trigger.
    """
    ids = [r["request_id"] for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request_id in fixture")
    by_id = {r["request_id"]: r for r in requests}
    order = {rid: i for i, rid in enumerate(ids)}
    steady = {r["request_id"] for r in requests if r.get("steady")} if pressure else set()
    held = [rid for rid in ids if pressure and rid not in steady]  # waiting for the trigger
    if pressure and not steady:
        raise ValueError("pressure replay needs at least one steady request")

    trial = Trial(
        token_ids={rid: [] for rid in ids},
        commit_ms={rid: [] for rid in ids},
    )
    for rid in ids:
        if rid not in held:
            trial.scheduled_arrival_ms[rid] = float(by_id[rid]["arrival_ms"])
    released: set[str] = set()
    step_commits: dict[str, int] = {}
    start = clock()

    def now_ms() -> float:
        return (clock() - start) * 1000.0

    def emit(request_id, token_id) -> None:
        t = now_ms()
        if request_id not in released:
            raise ContractViolation(f"emit for unknown or unreleased request {request_id!r}")
        if type(token_id) is not int:
            raise ContractViolation(f"token for {request_id} is {type(token_id).__name__}, not int")
        tokens = trial.token_ids[request_id]
        if len(tokens) >= by_id[request_id]["output_tokens"]:
            raise ContractViolation(f"{request_id} emitted more than output_tokens")
        step_commits[request_id] = step_commits.get(request_id, 0) + 1
        if step_commits[request_id] > MAX_COMMITS_PER_STEP:
            raise ContractViolation(f"{request_id} committed more than {MAX_COMMITS_PER_STEP} tokens in one step")
        tokens.append(token_id)
        trial.commit_ms[request_id].append(t)
        if request_id in steady and trial.trigger_ms is None and len(tokens) == TRIGGER_TOKEN:
            trial.trigger_ms = t
            for rid in held:
                trial.scheduled_arrival_ms[rid] = t + float(by_id[rid]["arrival_ms"])
            held.clear()

    def complete() -> bool:
        return all(len(trial.token_ids[r]) == by_id[r]["output_tokens"] for r in ids)

    def outstanding() -> bool:
        return any(len(trial.token_ids[r]) < by_id[r]["output_tokens"] for r in released)

    try:
        while not complete():
            now = now_ms()
            if now > deadline_ms:
                raise TimeoutError(f"replay exceeded {deadline_ms / 1000:.0f} s")
            pending = [r for r in trial.scheduled_arrival_ms if r not in released]
            due = sorted(
                (r for r in pending if trial.scheduled_arrival_ms[r] <= now),
                key=lambda r: (trial.scheduled_arrival_ms[r], order[r]),
            )
            if not due and not outstanding():
                if not pending:
                    raise ContractViolation("no work outstanding but requests remain unreleased (trigger never fired)")
                wake = min(trial.scheduled_arrival_ms[r] for r in pending)
                sleep(max(0.0, min(wake, deadline_ms) - now) / 1000.0)
                continue
            arrivals = []
            for rid in due:
                released.add(rid)
                r = by_id[rid]
                arrivals.append(
                    {
                        "request_id": rid,
                        "arrival_ms": trial.scheduled_arrival_ms[rid],
                        "prompt_ids": list(r["prompt_ids"]),
                        "output_tokens": r["output_tokens"],
                    }
                )
            step_commits.clear()
            t0 = now_ms()
            engine.step(arrivals, emit)
            trial.step_ms.append((t0, now_ms()))
            trial.steps += 1
        if now_ms() > deadline_ms:  # the last step finished every budget, but after the deadline
            raise TimeoutError(f"replay exceeded {deadline_ms / 1000:.0f} s")
    except (ContractViolation, TimeoutError) as exc:
        trial.error = f"{type(exc).__name__}: {exc}"
    return trial


def warmup(engine) -> Trial:
    """Untimed warmup on the brief's two fixed requests. Use a separate engine instance from the timed replay."""
    trial = replay(engine, WARMUP_REQUESTS)
    if not trial.ok:
        raise RuntimeError(f"warmup failed: {trial.error}")
    return trial


def timed_replay(make_engine: Callable[[], object], requests: list[dict], *, pressure: bool, device: str) -> Trial:
    """Warm up, then replay with a fresh engine, measuring peak allocated GPU memory for the timed replay only."""
    warmup(make_engine())
    engine = make_engine()
    cuda = device.startswith("cuda")
    if cuda:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    trial = replay(engine, requests, pressure=pressure)
    counters = getattr(engine, "counters", None)
    if counters is not None:
        trial.engine_steps = counters.to_json()
        trial.engine_requests = dict(getattr(counters, "requests", {})) or None
    if cuda:
        torch.cuda.synchronize()
        trial.peak_allocated_mib = torch.cuda.max_memory_allocated() / 2**20
    return trial
