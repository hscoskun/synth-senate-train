"""Job time and cost arithmetic (pure functions; no torch).

`senate-train estimate` measures how long one example takes at a few prompt lengths and fits
seconds(L) = c + a*L + b*L^2 (the L^2 term is attention). Summing that over the exact token
lengths of a dataset gives the hours of each stage; `run` turns them into a Slurm time limit.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

QUANTUM = 15 * 60  # time limits are rounded up to 15 minutes
FACTOR = 1.3  # time limit = 1.3 x estimate


def parse_time(value: str | int | None) -> int | None:
    """Slurm time ('HH:MM:SS', 'MM:SS', 'D-HH:MM:SS', 'D-HH', minutes) -> seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return value * 60
    s = str(value).strip()
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", s)
    if not m:
        raise ValueError(f"not a Slurm time: {value!r} (use HH:MM:SS)")
    days, a, b, c = m.groups()
    days = int(days or 0)
    if days and b is None:  # D-HH
        h, mi, se = int(a), 0, 0
    elif c is not None:  # HH:MM:SS
        h, mi, se = int(a), int(b), int(c)
    elif b is not None:  # MM:SS, or D-HH:MM
        h, mi, se = (int(a), int(b), 0) if days else (0, int(a), int(b))
    else:  # minutes
        h, mi, se = 0, int(a), 0
    return ((days * 24 + h) * 60 + mi) * 60 + se


def format_time(seconds: float) -> str:
    """Seconds -> 'HH:MM:SS' (or 'D-HH:MM:SS' from 24 h)."""
    s = int(math.ceil(seconds))
    days, rest = divmod(s, 86400)
    h, rest = divmod(rest, 3600)
    mi, se = divmod(rest, 60)
    return f"{days}-{h:02d}:{mi:02d}:{se:02d}" if days else f"{h:02d}:{mi:02d}:{se:02d}"


def round_up(seconds: float, quantum: int = QUANTUM) -> int:
    return int(math.ceil(max(seconds, 1) / quantum) * quantum)


@dataclass
class Fit:
    """seconds(L) = c + a*L + b*L^2 for one example of L tokens."""
    c: float
    a: float
    b: float

    def __call__(self, length: float) -> float:
        return self.c + self.a * length + self.b * length * length

    def total(self, lengths) -> float:
        return float(sum(self(L) for L in lengths))


def fit_time(lengths, seconds) -> Fit:
    """Least-squares fit with non-negative terms (falls back to simpler shapes)."""
    import numpy as np

    L = np.asarray(lengths, dtype=float)
    t = np.asarray(seconds, dtype=float)
    if len(L) == 0:
        raise ValueError("no timings to fit")
    if len(set(L.tolist())) >= 3:
        X = np.stack([np.ones_like(L), L, L * L], axis=1)
        c, a, b = np.linalg.lstsq(X, t, rcond=None)[0]
        if c >= 0 and a >= 0 and b >= 0:
            return Fit(float(c), float(a), float(b))
    if len(set(L.tolist())) >= 2:
        X = np.stack([np.ones_like(L), L], axis=1)
        c, a = np.linalg.lstsq(X, t, rcond=None)[0]
        if a >= 0:
            return Fit(float(max(c, 0.0)), float(a), 0.0)
    return Fit(0.0, float(t.sum() / max(L.sum(), 1.0)), 0.0)


@dataclass
class Speed:
    """Measured speed of one model + settings on one GPU type (saved in throughput.json)."""
    key: str
    gpu: str
    model: str
    train: Fit
    forward: Fit
    load_seconds: float
    peak_memory_gb: float | None = None
    total_memory_gb: float | None = None
    measured_at: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Speed":
        d = dict(d)
        d["train"], d["forward"] = Fit(**d["train"]), Fit(**d["forward"])
        return cls(**d)


def speed_key(gpu_family: str, model: str, lora_r: int | None, grad_ckpt: bool) -> str:
    return f"{gpu_family}|{model}|r={lora_r}|gc={int(bool(grad_ckpt))}"


def gpu_family_of(name: str, known: str | None = None) -> str:
    """Normalize a CUDA device name ('NVIDIA A100-SXM4-80GB') to a family ('A100')."""
    for fam in filter(None, [known, "H200", "H100", "A100", "A40", "L40S", "L40", "A6000",
                             "V100", "GB10", "GH200", "B200"]):
        if fam.lower() in name.lower():
            return fam
    return name


def load_speeds(path: Path) -> dict[str, Speed]:
    if not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: Speed.from_dict(v) for k, v in raw.items()}


def save_speed(path: Path, speed: Speed) -> None:
    speeds = load_speeds(path)
    speeds[speed.key] = speed
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({k: asdict(v) for k, v in speeds.items()}, indent=2),
                          encoding="utf-8")


@dataclass
class RunEstimate:
    train_s: float  # all epochs (upper bound: early stopping can end sooner)
    val_evals_s: float  # validation evaluations during training
    final_eval_s: float  # best adapter on val + test
    load_s: float  # model loading, once per job

    @property
    def total_s(self) -> float:
        return self.train_s + self.val_evals_s + self.final_eval_s + self.load_s


def estimate_run(speed: Speed, *, train_lengths, val_lengths, eval_lengths, epochs: int = 1,
                 evals_per_epoch: int = 4, eval_at_start: bool = True,
                 training: bool = True) -> RunEstimate:
    """train_lengths: training examples; val_lengths: the validation sample scored at every
    validation; eval_lengths: everything the final evaluation scores (val + test).
    speed.forward already includes all scoring passes per example."""
    val_once = speed.forward.total(val_lengths)
    train_s = epochs * speed.train.total(train_lengths) if training else 0.0
    n_evals = (evals_per_epoch * epochs + int(eval_at_start)) if training else 0
    final = speed.forward.total(eval_lengths)
    return RunEstimate(train_s, n_evals * val_once, final, speed.load_seconds)


def time_limit(total_s: float, max_time_s: int | None, load_s: float = 0.0,
               factor: float = FACTOR) -> tuple[int, int]:
    """(time limit per job, number of jobs). 1.3 x estimate rounded up to 15 min, capped by
    the QOS limit; longer runs are split into several jobs that continue one another."""
    want = round_up(total_s * factor)
    if max_time_s is None or want <= max_time_s:
        return want, 1
    usable = max(max_time_s - load_s - 600, max_time_s * 0.5)
    return int(max_time_s), int(math.ceil(total_s * 1.1 / usable))


def charge(total_s: float, gpus: int, per_gpu_hour: float) -> float:
    return total_s / 3600.0 * gpus * per_gpu_hour


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f}"
