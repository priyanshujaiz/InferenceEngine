"""Driver contract: release order, Pressure trigger, idle waits, contract checks, deadline."""

import pytest

from harness.driver import replay


class FakeClock:
    """Manual clock: time only moves when an engine step or sleep advances it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1000.0

    def sleep(self, s):
        self.t += s


class EchoEngine:
    """Each step: emit one token (its request's commit count) for every active request; each step costs step_ms."""

    def __init__(self, clock, step_ms=10.0, per_step=1):
        self.clock, self.step_ms, self.per_step = clock, step_ms, per_step
        self.active = {}
        self.arrival_log = []  # (time_ms, [request ids]) per step

    def step(self, arrivals, emit):
        self.arrival_log.append((self.clock.t * 1000, [a["request_id"] for a in arrivals]))
        for a in arrivals:
            assert set(a) == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"}  # no `steady`
            self.active[a["request_id"]] = [0, a["output_tokens"]]
        self.clock.advance_ms(self.step_ms)
        for rid, st in list(self.active.items()):
            for _ in range(self.per_step):
                if st[0] < st[1]:
                    emit(rid, st[0])
                    st[0] += 1
            if st[0] == st[1]:
                del self.active[rid]


def req(rid, arrival, out=3, steady=False):
    return {"request_id": rid, "arrival_ms": arrival, "prompt_ids": [1, 2], "output_tokens": out, "steady": steady}


def run(requests, pressure=False, **kw):
    clock = FakeClock()
    engine = EchoEngine(clock, **kw)
    trial = replay(engine, requests, pressure=pressure, clock=clock, sleep=clock.sleep)
    return trial, engine


def test_burst_release_order_and_idle_wait():
    trial, engine = run([req("a", 0, out=2), req("b", 0, out=1), req("c", 500, out=1)])
    assert trial.ok, trial.error
    assert engine.arrival_log[0] == (0.0, ["a", "b"])  # fixture order on ties
    assert engine.arrival_log[-1] == (500.0, ["c"])  # slept until the next release, no busy steps
    assert trial.commit_ms["c"] == [510.0]
    assert trial.token_ids == {"a": [0, 1], "b": [0], "c": [0]}


def test_pressure_trigger_on_first_fourth_token():
    requests = [req("s0", 0, out=12, steady=True), req("s1", 0, out=12, steady=True),
                req("p0", 0, out=2), req("p1", 25, out=2)]
    trial, engine = run(requests, pressure=True)
    assert trial.ok, trial.error
    assert trial.trigger_ms == 40.0  # 4th token committed in the 4th 10 ms step
    assert trial.scheduled_arrival_ms["p0"] == 40.0 and trial.scheduled_arrival_ms["p1"] == 65.0
    released_at = {rid: t for t, rids in engine.arrival_log for rid in rids}
    assert released_at["p0"] == 40.0 and released_at["p1"] == 70.0  # delivered at the next step after due


def test_contract_violations_are_reported():
    trial, _ = run([req("a", 0, out=20)], per_step=9)
    assert not trial.ok and "more than 8" in trial.error

    class OverEmit(EchoEngine):
        def step(self, arrivals, emit):
            for a in arrivals:
                for i in range(a["output_tokens"] + 1):
                    emit(a["request_id"], i)

    clock = FakeClock()
    t = replay(OverEmit(clock), [req("a", 0, out=2)], clock=clock, sleep=clock.sleep)
    assert "more than output_tokens" in t.error

    class BadType(EchoEngine):
        def step(self, arrivals, emit):
            emit(arrivals[0]["request_id"], 1.0)

    t = replay(BadType(clock), [req("a", 0)], clock=clock, sleep=clock.sleep)
    assert "not int" in t.error

    class Unknown(EchoEngine):
        def step(self, arrivals, emit):
            emit("zzz", 1)

    t = replay(Unknown(clock), [req("a", 0)], clock=clock, sleep=clock.sleep)
    assert "unknown" in t.error


def test_deadline():
    clock = FakeClock()
    engine = EchoEngine(clock, step_ms=1000.0)
    trial = replay(engine, [req("a", 0, out=200)], clock=clock, sleep=clock.sleep, deadline_ms=5000)
    assert not trial.ok and "TimeoutError" in trial.error
    assert trial.steps == 6  # stopped at the first check after 5 s, not after all 200 tokens


def test_trigger_never_fired_is_reported():
    """No steady stream reaches its 4th token, so the delayed requests can never be released."""
    trial, _ = run([req("s0", 0, out=3, steady=True), req("p0", 0, out=2)], pressure=True)
    assert not trial.ok and "trigger never fired" in trial.error
    assert trial.token_ids["p0"] == []


def test_duplicate_request_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        run([req("a", 0), req("a", 10)])



def test_deadline_after_last_step():
    """The last step completes every budget but ends after the deadline: the replay still fails."""
    clock = FakeClock()
    engine = EchoEngine(clock, step_ms=4000.0)
    trial = replay(engine, [req("a", 0, out=2)], clock=clock, sleep=clock.sleep, deadline_ms=5000)
    assert trial.token_ids["a"] == [0, 1] and trial.steps == 2
    assert not trial.ok and "TimeoutError" in trial.error


def test_step_times_and_worst_gap_explanation():
    from harness.metrics import explain_worst_gap

    trial, _ = run([req("a", 0, out=3), req("b", 0, out=1), req("c", 30, out=1)])
    assert trial.ok, trial.error
    assert trial.step_ms == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0)]
    assert trial.commit_ms["a"] == [10.0, 20.0, 30.0]
    g = explain_worst_gap(trial, "a")
    assert g["gap_ms"] == 10.0 and g["token_index"] == 1
    assert g["from_step"] == 0 and [s["index"] for s in g["steps"]] == [0, 1]
    assert all("engine" not in s for s in g["steps"])  # EchoEngine keeps no counters
