"""Score val + test with the selected adapter (or the base model) -> predictions.parquet.

Work is split into chunks written as predictions/<split>/part-NNNNN.parquet; a restarted job
skips finished chunks, so an evaluation can span several jobs.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from senate_train.control import Deadline, StopFlag
from senate_train.data import Example, prompt_sha1
from senate_train.engine.model import load_model
from senate_train.engine.score import Encoder, choice_logprobs, make_plan


def prediction_row(ex: Example, logps: list[float], choices: list[str], n_tokens: int) -> dict:
    m = max(logps)
    exps = [math.exp(lp - m) for lp in logps]
    z = sum(exps)
    probs = [e / z for e in exps]
    pred = choices[max(range(len(choices)), key=lambda i: logps[i])]
    row = {"id": ex.id, "split": ex.split, "gold": ex.label, "pred": pred,
           "correct": pred == ex.label}
    for c, lp, p in zip(choices, logps, probs):
        row[f"logp_{c.lower()}"] = lp
        row[f"p_{c.lower()}"] = p
    row["answer_mass"] = sum(math.exp(lp) for lp in logps)
    row["n_prompt_tokens"] = n_tokens
    row["prompt_sha1"] = prompt_sha1(ex.messages)
    for k, v in ex.meta.items():  # scalar facts for analysis (lists like speech_ids are skipped)
        if k not in row and (v is None or isinstance(v, (str, int, float, bool))):
            row[k] = v
    return row


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def evaluate(run, *, model_dir: Path, tokenizer, splits: dict[str, list[Example]],
             deadline: Deadline, stop: StopFlag, log: Callable[[str], None] = print) -> str:
    """Returns "done" or "interrupted"."""
    choices = run.recipe["choices"]
    enc = Encoder(tokenizer, run.recipe["prompt_format"])
    plan = make_plan(tokenizer, choices, run.recipe["prompt_format"])
    size = run.recipe["eval"]["chunk_size"]
    adapter = run.adapter_dir if (run.adapter_dir / "adapter_config.json").exists() else None
    if run.training and adapter is None:
        raise FileNotFoundError(f"no trained adapter in {run.adapter_dir}")
    log(f"evaluating {'adapter ' + str(adapter) if adapter else 'the base model (no training)'}"
        f"; choices: {plan.describe(tokenizer)}")
    model = None
    chunks = [(split, k) for split, exs in splits.items()
              for k in range(math.ceil(len(exs) / size))]
    done = sum((run.predictions_dir / s / f"part-{k:05d}.parquet").exists() for s, k in chunks)
    run.set_stage("evaluate", chunks_total=len(chunks), chunks_done=done)
    per_example = None
    for split, k in chunks:
        part = run.predictions_dir / split / f"part-{k:05d}.parquet"
        if part.exists():
            continue
        batch = splits[split][k * size:(k + 1) * size]
        if per_example is not None and not deadline.allows(per_example * len(batch) * 1.2 + 60):
            return "interrupted"
        if model is None:
            model = load_model(model_dir, adapter=adapter, trainable=False)
        t0, rows = time.time(), []
        for ex in batch:
            ids = enc.ids(ex)
            rows.append(prediction_row(ex, choice_logprobs(model, ids, plan), choices, len(ids)))
            if stop.requested:
                return "interrupted"
        per_example = (time.time() - t0) / max(len(batch), 1)
        _write_parquet(pd.DataFrame(rows), part)
        done += 1
        run.set_stage("evaluate", chunks_done=done)
        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        log(f"{split} chunk {k + 1}: {len(rows)} examples, accuracy {acc:.3f}, "
            f"{per_example:.2f}s/example ({done}/{len(chunks)} chunks)")
    parts = [pd.read_parquet(run.predictions_dir / s / f"part-{k:05d}.parquet")
             for s, k in chunks]
    if not parts:
        raise ValueError("nothing to evaluate (no val/test examples)")
    _write_parquet(pd.concat(parts, ignore_index=True), run.path("predictions.parquet"))
    return "done"
