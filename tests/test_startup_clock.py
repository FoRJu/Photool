"""The start's step times in serve.log (backend/startup_clock.py)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from startup_clock import StartupClock


class FakeTime:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _clock(**kw):
    said, t = [], FakeTime()
    # The watcher thread ticks hourly here: the test calls check() itself.
    clock = StartupClock(say=said.append, clock=t, watch_after=kw.pop("watch_after", 0), tick=3600, **kw)
    return clock, said, t


class TestSteps:
    def test_a_quick_start_says_only_how_long_it_took(self):
        clock, said, t = _clock()
        clock.step("opening the catalog"); t.now += 0.2
        clock.step("starting the queue"); t.now += 0.3
        assert clock.done() == 0.5
        assert said == ["[startup] Started in 0.5 s (slowest: starting the queue, 0.3 s)"]

    def test_a_slow_step_is_named_with_its_time(self):
        clock, said, t = _clock()
        clock.step("opening the catalog"); t.now += 0.2
        clock.step("setting up smart search"); t.now += 342.0
        clock.step("setting up MCP"); t.now += 0.1
        clock.done()
        assert "[startup] setting up smart search: 342.0 s" in said
        assert not any("opening the catalog:" in s for s in said)
        assert said[-1].endswith("(slowest: setting up smart search, 342.0 s)")


class TestWatch:
    def test_a_step_that_runs_long_is_reported_while_it_runs(self):
        clock, said, t = _clock(watch_after=30, watch_every=60)
        clock.step("forgetting indexed exports")
        t.now += 10; clock.check()
        assert said == []
        t.now += 25; clock.check()
        assert said[0] == "[startup] Still forgetting indexed exports after 35 s; it is at:"
        assert any("test_startup_clock.py" in s for s in said[1:])   # where the starting thread is

    def test_reported_again_only_once_a_minute(self):
        clock, said, t = _clock(watch_after=30, watch_every=60)
        clock.step("setting up smart search")
        t.now += 31; clock.check()
        first = len(said)
        t.now += 20; clock.check()
        assert len(said) == first
        t.now += 45; clock.check()
        assert len(said) > first and said[first].startswith("[startup] Still setting up smart search after 96 s")

    def test_a_new_step_starts_its_own_watch(self):
        clock, said, t = _clock(watch_after=30, watch_every=60)
        clock.step("one"); t.now += 29
        clock.step("two"); t.now += 29; clock.check()
        assert not any(s.startswith("[startup] Still") for s in said)

    def test_the_watcher_thread_stops_when_the_start_is_done(self):
        said = []
        clock = StartupClock(say=said.append, watch_after=0.05, watch_every=10, tick=0.01)
        clock.step("waiting")
        deadline = time.time() + 2
        while not any(s.startswith("[startup] Still waiting") for s in said) and time.time() < deadline:
            time.sleep(0.01)
        clock.done()
        assert any(s.startswith("[startup] Still waiting") for s in said)
        clock._watcher.join(timeout=1)
        assert not clock._watcher.is_alive()
