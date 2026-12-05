"""LoRA fine-tuning: one example per forward pass, gradient accumulation, periodic validation,
early stopping, best-adapter selection, atomic checkpoints and exact resume.

Resume: a checkpoint holds the adapter, optimizer, counters and the RNG state at the start of
the next step; each epoch's order comes from (seed, epoch). So stopping after step k and
resuming gives the same result as never stopping.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from senate_train.control import Deadline, StopFlag
from senate_train.engine.model import (load_model, rng_state, set_rng_state, set_seed,
                                       trainable_parameters)
from senate_train.engine.score import Encoder, choice_logprobs, gold_logprob, make_plan
from senate_train.files import append_jsonl, atomic_write_text, read_json, write_json

LOWER_IS_BETTER = {"val_nll": True, "val_accuracy": False, "val_balanced_accuracy": False}


@dataclass
class TrainResult:
    status: str  # "done" | "interrupted"
    reason: str | None = None
    best: dict | None = None
    global_step: int = 0


def warmup_cosine(step: int, total: int, warmup_frac: float = 0.05) -> float:
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def eval_steps(steps_per_epoch: int, epochs: int, per_epoch: int, total: int) -> set[int]:
    """Global steps after which to validate: `per_epoch` evenly spaced points per epoch, and the
    last step."""
    out = {total}
    for e in range(epochs):
        for k in range(1, per_epoch + 1):
            s = e * steps_per_epoch + max(1, round(k * steps_per_epoch / per_epoch))
            if s <= total:
                out.add(s)
    return out


def validate(model, enc: Encoder, plan, examples, choices: list[str]) -> dict:
    """loss (full-vocabulary NLL of the gold answer), nll (2-way), accuracy, balanced accuracy."""
    model.eval()
    gold_idx = {c: i for i, c in enumerate(choices)}
    losses, nlls, correct = [], [], []
    per_class: dict[int, list[bool]] = {}
    for ex in examples:
        lps = choice_logprobs(model, enc.ids(ex), plan)
        g = gold_idx[ex.label]
        norm = torch.log_softmax(torch.tensor(lps, dtype=torch.float64), dim=0)
        losses.append(-lps[g])
        nlls.append(-float(norm[g]))
        ok = int(np.argmax(lps)) == g
        correct.append(ok)
        per_class.setdefault(g, []).append(ok)
    n = len(examples)
    return {"n": n, "loss": float(np.mean(losses)) if n else None,
            "nll": float(np.mean(nlls)) if n else None,
            "accuracy": float(np.mean(correct)) if n else None,
            "balanced_accuracy": float(np.mean([np.mean(v) for v in per_class.values()]))
            if n else None}


def is_better(new: dict, best: dict | None, select_by: str) -> bool:
    if best is None:
        return True
    key = select_by.removeprefix("val_")
    a, b = new.get(key), best.get(key)
    if a is None or b is None:
        return False
    if a == b:
        return (new.get("nll") or math.inf) < (best.get("nll") or math.inf)
    return a < b if LOWER_IS_BETTER[select_by] else a > b


# ---- checkpoints ------------------------------------------------------------------------

def save_checkpoint(root: Path, model, optimizer, state: dict, rng: dict) -> Path:
    """Write step-N.tmp/, mark it COMPLETE, rename it to step-N/, then point LATEST at it.
    A kill at any moment leaves the previous complete checkpoint usable."""
    root.mkdir(parents=True, exist_ok=True)
    name = f"step-{state['global_step']:06d}"
    tmp = root / f"{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp))
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    torch.save(rng, tmp / "rng.pt")
    write_json(tmp / "trainer_state.json", state)
    (tmp / "COMPLETE").write_text("ok", encoding="utf-8")
    final = root / name
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    atomic_write_text(root / "LATEST", name)
    for p in root.iterdir():
        if p.is_dir() and p.name != name:
            shutil.rmtree(p, ignore_errors=True)
    return final


def latest_checkpoint(root: Path) -> Path | None:
    if not root.exists():
        return None
    pointer = root / "LATEST"
    if pointer.exists():
        p = root / pointer.read_text(encoding="utf-8").strip()
        if (p / "COMPLETE").exists():
            return p
    done = sorted(p for p in root.glob("step-*")
                  if p.is_dir() and not p.name.endswith(".tmp") and (p / "COMPLETE").exists())
    return done[-1] if done else None


def load_checkpoint(path: Path, model, optimizer) -> dict:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(path / "adapter_model.safetensors")))
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu",
                                         weights_only=False))
    set_rng_state(torch.load(path / "rng.pt", weights_only=False))
    return read_json(path / "trainer_state.json")


# ---- the loop ---------------------------------------------------------------------------

def train(run, *, model_dir: Path, tokenizer, train_examples: list, val_examples: list,
          deadline: Deadline, stop: StopFlag,
          log: Callable[[str], None] = print) -> TrainResult:
    cfg = run.recipe["train"]
    choices = run.recipe["choices"]
    enc = Encoder(tokenizer, run.recipe["prompt_format"])
    plan = make_plan(tokenizer, choices, run.recipe["prompt_format"])
    gold_idx = {c: i for i, c in enumerate(choices)}
    log(f"choices: {plan.describe(tokenizer)}")

    set_seed(run.seed)
    model = load_model(model_dir, lora=cfg["lora"], trainable=True,
                       gradient_checkpointing=cfg["gradient_checkpointing"])
    n_train, n_total = trainable_parameters(model)
    log(f"trainable parameters: {n_train:,} of {n_total:,} ({100 * n_train / n_total:.2f}%)")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95),
                            weight_decay=cfg["weight_decay"])

    n, bs, epochs = len(train_examples), cfg["batch_size"], cfg["epochs"]
    if n == 0:
        raise ValueError("no training examples")
    spe = math.ceil(n / bs)
    total = spe * epochs if not cfg["max_steps"] else min(spe * epochs, cfg["max_steps"])
    evals = eval_steps(spe, epochs, cfg["evals_per_epoch"], total) if val_examples else set()
    st = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best": None, "evals": [],
          "bad_evals": 0, "stopped_early": False}
    ckpt = latest_checkpoint(run.checkpoints_dir)
    if ckpt is not None:
        st = load_checkpoint(ckpt, model, opt)
        log(f"resumed from {ckpt.name}: step {st['global_step']} of {total}")
    log(f"{n} training examples, batch {bs}, {spe} steps/epoch, up to {epochs} epochs "
        f"({total} steps); {len(val_examples)} validation examples, validation after steps "
        f"{sorted(evals)}")

    timing = {"step": None, "eval": None, "save": 30.0}
    last_ckpt = time.time()
    log_path = run.path("train_log.jsonl")

    def checkpoint(rng: dict) -> None:
        nonlocal last_ckpt
        t = time.time()
        save_checkpoint(run.checkpoints_dir, model, opt, st, rng)
        timing["save"] = time.time() - t
        last_ckpt = time.time()

    def run_eval() -> None:
        t = time.time()
        m = validate(model, enc, plan, val_examples, choices)
        m.update(step=st["global_step"], epoch=round(st["global_step"] / spe, 3))
        out = run.evals_dir / f"step-{st['global_step']:06d}"
        model.save_pretrained(str(out))
        write_json(out / "metrics.json", m)
        st["evals"].append(m)
        if is_better(m, st["best"], cfg["select_by"]):
            st["best"], st["bad_evals"] = m, 0
        else:
            st["bad_evals"] += 1
        patience = cfg["early_stopping_patience"]
        if patience and st["bad_evals"] >= patience:
            st["stopped_early"] = True
        timing["eval"] = time.time() - t
        model.train()
        append_jsonl(log_path, {"step": st["global_step"], "val": m})
        log(f"validation at step {st['global_step']}: nll {m['nll']:.4f}, loss {m['loss']:.4f}, "
            f"accuracy {m['accuracy']:.4f}, balanced {m['balanced_accuracy']:.4f}"
            + ("  <- best" if st["best"] is m else "")
            + ("  (early stop)" if st["stopped_early"] else ""))

    if evals and cfg["eval_at_start"] and st["global_step"] == 0 and not st["evals"]:
        run_eval()
        checkpoint(rng_state())

    model.train()
    seg_start, tokens_seg = time.time(), 0
    while st["global_step"] < total and not st["stopped_early"]:
        order = np.random.default_rng([run.seed, st["epoch"]]).permutation(n)
        while st["step_in_epoch"] < spe and st["global_step"] < total and not st["stopped_early"]:
            nxt = st["global_step"] + 1
            need = (timing["step"] or 0) * 1.2 + (timing["eval"] or 0) * (nxt in evals) \
                + timing["save"]
            if timing["step"] is not None and not deadline.allows(need):
                checkpoint(rng_state())
                return TrainResult("interrupted", "deadline", st["best"], st["global_step"])
            step_rng = rng_state()
            idx = order[st["step_in_epoch"] * bs:(st["step_in_epoch"] + 1) * bs]
            lr = cfg["lr"] * warmup_cosine(st["global_step"], total, cfg["warmup_ratio"])
            for g in opt.param_groups:
                g["lr"] = lr
            t0, loss_sum, ntok = time.time(), 0.0, 0
            for i in idx:
                ex = train_examples[int(i)]
                ids = enc.ids(ex)
                loss = -gold_logprob(model, ids, plan, gold_idx[ex.label]) / len(idx)
                loss.backward()
                loss_sum += float(loss.detach())
                ntok += len(ids)
                if stop.requested:
                    opt.zero_grad(set_to_none=True)
                    checkpoint(step_rng)  # state at the start of this (unfinished) step
                    return TrainResult("interrupted", stop.reason, st["best"], st["global_step"])
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
            st["global_step"] += 1
            st["step_in_epoch"] += 1
            dt = time.time() - t0
            timing["step"] = dt if timing["step"] is None else 0.8 * timing["step"] + 0.2 * dt
            tokens_seg += ntok
            eta = (total - st["global_step"]) * timing["step"]
            rec = {"step": st["global_step"], "epoch": round(st["global_step"] / spe, 3),
                   "loss": loss_sum, "lr": lr, "grad_norm": gnorm, "step_s": round(dt, 2),
                   "tokens_per_s": round(tokens_seg / (time.time() - seg_start), 1),
                   "eta_s": round(eta)}
            append_jsonl(log_path, rec)
            log(f"step {st['global_step']}/{total} loss {loss_sum:.4f} lr {lr:.2e} "
                f"grad {gnorm:.2f} {dt:.1f}s/step eta {eta / 3600:.2f}h")
            if st["global_step"] in evals:
                run_eval()
                checkpoint(rng_state())
            elif time.time() - last_ckpt > cfg["checkpoint_minutes"] * 60:
                checkpoint(rng_state())
            run.set_stage("train", global_step=st["global_step"], total_steps=total,
                          eta_s=round(eta), best=st["best"])
        if st["step_in_epoch"] >= spe:
            st["epoch"] += 1
            st["step_in_epoch"] = 0
    checkpoint(rng_state())
    best = finalize(run, st, cfg["select_by"], log)
    return TrainResult("done", None, best, st["global_step"])


def finalize(run, st: dict, select_by: str, log: Callable[[str], None] = print) -> dict | None:
    """Copy the best validated adapter to adapter/ (or the last state if there was no val)."""
    best = None
    for m in st["evals"]:
        if is_better(m, best, select_by):
            best = m
    if run.adapter_dir.exists():
        shutil.rmtree(run.adapter_dir)
    if best is not None:
        src = run.evals_dir / f"step-{best['step']:06d}"
    else:
        src = latest_checkpoint(run.checkpoints_dir)
    shutil.copytree(src, run.adapter_dir,
                    ignore=shutil.ignore_patterns("optimizer.pt", "rng.pt", "trainer_state.json",
                                                  "COMPLETE", "metrics.json"))
    info = {"selected_by": select_by, "best": best, "steps_trained": st["global_step"],
            "stopped_early": st["stopped_early"], "evals": st["evals"]}
    write_json(run.path("best.json"), info)
    log(f"selected adapter: step {best['step'] if best else st['global_step']} "
        f"(by {select_by})")
    # checkpoints/ is removed by the pipeline only after it has recorded training as done
    return best
