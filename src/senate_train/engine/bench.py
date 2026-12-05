"""Time real examples on this GPU (for `senate-train estimate`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from senate_train.engine.model import load_model
from senate_train.engine.score import Encoder, choice_logprobs, gold_logprob, make_plan
from senate_train.sizing import fit_time


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(*, model_dir: Path, recipe: dict, tokenizer, examples: list,
              log: Callable[[str], None] = print) -> dict:
    """Times one training step (forward + backward) and one scoring pass at the 10/50/90/100th
    percentile prompt lengths, then fits seconds(L). Also reports peak GPU memory, so a prompt
    that does not fit shows up here and not hours into a run."""
    train_cfg = recipe.get("train")
    enc = Encoder(tokenizer, recipe["prompt_format"])
    plan = make_plan(tokenizer, recipe["choices"], recipe["prompt_format"])
    gold_idx = {c: i for i, c in enumerate(recipe["choices"])}
    t0 = time.time()
    grad_ckpt = bool(train_cfg and train_cfg["gradient_checkpointing"])
    model = load_model(model_dir, lora=train_cfg["lora"] if train_cfg else None,
                       trainable=bool(train_cfg), gradient_checkpointing=grad_ckpt)
    load_s = time.time() - t0
    ids = [enc.ids(e) for e in examples]
    lengths = np.array([len(x) for x in ids])
    picks = sorted({int(np.argmin(np.abs(lengths - np.percentile(lengths, q))))
                    for q in (10, 50, 90, 100)}, key=lambda i: lengths[i])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def train_once(i: int) -> float:
        _sync()
        t = time.time()
        loss = -gold_logprob(model, ids[i], plan, gold_idx[examples[i].label])
        loss.backward()
        model.zero_grad(set_to_none=True)
        _sync()
        return time.time() - t

    def forward_once(i: int) -> float:
        _sync()
        t = time.time()
        choice_logprobs(model, ids[i], plan)
        _sync()
        return time.time() - t

    train_t, fwd_t = [], []
    if train_cfg:
        model.train()
        train_once(picks[0])  # warm-up
        for i in picks:
            train_t.append(train_once(i))
            log(f"  train step at {lengths[i]:>6} tokens: {train_t[-1]:.2f}s")
    model.eval()
    forward_once(picks[0])  # warm-up
    for i in picks:
        fwd_t.append(forward_once(i))
        log(f"  scoring   at {lengths[i]:>6} tokens: {fwd_t[-1]:.2f}s")
    picked = [int(lengths[i]) for i in picks]
    out = {"load_s": load_s, "lengths": picked, "train_s": train_t, "forward_s": fwd_t,
           "train_fit": fit_time(picked, train_t) if train_t else None,
           "forward_fit": fit_time(picked, fwd_t), "max_tokens": int(lengths.max()),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "peak_memory_gb": None, "total_memory_gb": None}
    if torch.cuda.is_available():
        out["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        out["total_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return out
