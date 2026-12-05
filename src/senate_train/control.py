"""When to stop: the Slurm time limit (deadline) and signals (Ctrl-C, scancel, timeout)."""

from __future__ import annotations

import math
import os
import signal
import time


class Deadline:
    """End of the current job. Work stops early enough to save and continue in a new job."""

    def __init__(self, end: float | None, margin: float = 120.0):
        self.end = end
        self.margin = margin

    @classmethod
    def from_env(cls) -> "Deadline":
        """SLURM_JOB_END_TIME if Slurm sets it, else job start + time limit (both from job.sh)."""
        ends = []
        if os.environ.get("SLURM_JOB_END_TIME", "").isdigit():
            ends.append(float(os.environ["SLURM_JOB_END_TIME"]))
        start, limit = os.environ.get("SENATE_TRAIN_JOB_START"), os.environ.get(
            "SENATE_TRAIN_TIME_LIMIT")
        if start and limit and start.isdigit() and limit.isdigit():
            ends.append(float(start) + float(limit))
        return cls(min(ends) if ends else None)

    def remaining(self) -> float:
        return math.inf if self.end is None else self.end - time.time()

    def allows(self, seconds: float) -> bool:
        """True if `seconds` more work still ends before the deadline (minus a safety margin)."""
        return self.remaining() - self.margin > seconds


class StopFlag:
    """Set by SIGTERM/SIGINT/SIGUSR1; the loops check it between examples, then save and exit."""

    def __init__(self):
        self.reason: str | None = None

    @property
    def requested(self) -> bool:
        return self.reason is not None

    def request(self, reason: str) -> None:
        self.reason = reason

    def install(self) -> "StopFlag":
        def handler(signum, _frame):
            if self.reason is not None and signum == signal.SIGINT:
                raise KeyboardInterrupt  # second Ctrl-C: stop now
            self.request(signal.Signals(signum).name)
            print(f"[senate-train] got {self.reason}: finishing the current example, then "
                  "saving", flush=True)

        for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):  # not the main thread / not supported here
                    pass
        return self
