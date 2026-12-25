"""How long each step of the server's start takes, in serve.log.

A start that usually takes seconds has twice sat silent for minutes between
two of its "[startup]" lines, with nothing to say which step it was in. The
start is now cut into named steps:

- a step slower than SLOW_SECONDS says how long it took when it ends;
- the whole start says how long it took, and which step was slowest;
- a step still running after WATCH_AFTER_SECONDS is reported while it runs,
  with where the starting thread is in the code, and again every
  WATCH_EVERY_SECONDS: a step that hangs is named while it hangs, not only if
  it ever ends.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Callable, Optional

SLOW_SECONDS = 1.0
WATCH_AFTER_SECONDS = 30.0
WATCH_EVERY_SECONDS = 60.0
# How many of the starting thread's innermost frames a stall report shows.
STACK_FRAMES = 8


class StartupClock:
    def __init__(self, say: Callable[[str], None] = print, slow: float = SLOW_SECONDS,
                 watch_after: float = WATCH_AFTER_SECONDS, watch_every: float = WATCH_EVERY_SECONDS,
                 clock: Callable[[], float] = time.perf_counter, tick: float = 1.0):
        self._say = say
        self._slow = slow
        self._watch_after = watch_after
        self._watch_every = watch_every
        self._clock = clock
        self._tick = tick
        self._thread_id = threading.get_ident()
        self._lock = threading.Lock()
        self._began = clock()
        self._step: Optional[str] = None
        self._step_began = self._began
        self._reported_at: Optional[float] = None
        self._slowest: tuple[float, str] = (0.0, "")
        self._done = threading.Event()
        self._watcher: Optional[threading.Thread] = None

    # ── Steps ────────────────────────────────────────────────────────

    def step(self, name: str) -> None:
        """End the step running (if any) and begin ``name``."""
        now = self._clock()
        with self._lock:
            self._end(now)
            self._step, self._step_began, self._reported_at = name, now, None
        if self._watcher is None and self._watch_after > 0:
            self._watcher = threading.Thread(target=self._watch, name="startup-clock", daemon=True)
            self._watcher.start()

    def done(self) -> float:
        """End the last step and the start; answers how long the start took."""
        now = self._clock()
        with self._lock:
            self._end(now)
            self._step = None
        self._done.set()
        total = now - self._began
        slowest = f" (slowest: {self._slowest[1]}, {self._slowest[0]:.1f} s)" if self._slowest[1] else ""
        self._say(f"[startup] Started in {total:.1f} s{slowest}")
        return total

    def _end(self, now: float) -> None:
        if self._step is None:
            return
        took = now - self._step_began
        if took > self._slowest[0]:
            self._slowest = (took, self._step)
        if took >= self._slow:
            self._say(f"[startup] {self._step}: {took:.1f} s")

    # ── The watch ────────────────────────────────────────────────────

    def check(self) -> None:
        """Report the step running if it has run too long (the watcher calls
        this every tick; a test may call it itself)."""
        now = self._clock()
        with self._lock:
            name, began, reported = self._step, self._step_began, self._reported_at
            if name is None or now - began < self._watch_after:
                return
            if reported is not None and now - reported < self._watch_every:
                return
            self._reported_at = now
        self._say(f"[startup] Still {name} after {now - began:.0f} s; it is at:")
        for line in self.where():
            self._say(f"[startup]   {line}")

    def where(self) -> list[str]:
        """The starting thread's innermost frames, one line each."""
        frame = sys._current_frames().get(self._thread_id)
        if frame is None:
            return ["(the starting thread has ended)"]
        stack = traceback.extract_stack(frame)[-STACK_FRAMES:]
        return [f"{_short_path(f.filename)}:{f.lineno} in {f.name}: {(f.line or '').strip()}" for f in stack]

    def _watch(self) -> None:
        while not self._done.wait(self._tick):
            try:
                self.check()
            except Exception:
                pass


def _short_path(filename: str) -> str:
    """The file's name and its folder, enough to find it."""
    parts = filename.replace("\\", "/").split("/")
    return "/".join(parts[-2:])
