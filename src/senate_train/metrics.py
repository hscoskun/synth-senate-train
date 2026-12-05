"""Evaluation metrics for vote predictions. No torch here, so this file can be tested anywhere.

A prediction is a dict {"gold", "pred", "correct", "meta"}; "pred" may be None (unparsable
generation, counted as wrong). If meta.sample_weight is present (rows from
scripts/make_eval_sample.py), every metric is weighted so it estimates the full-split value.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction


def _meta(p):
    return p.get("meta") or {}


def weight(p) -> float:
    w = _meta(p).get("sample_weight")
    return float(w) if w is not None else 1.0


def _wsum(rows):
    return sum(weight(p) for p in rows)


def accuracy(rows) -> float | None:
    tot = _wsum(rows)
    return sum(weight(p) for p in rows if p["pred"] == p["gold"]) / tot if tot else None


def prf(rows, choices) -> dict:
    """Weighted precision / recall / F1 per label, plus macro F1 and macro (balanced) accuracy."""
    out = {}
    for c in choices:
        tp = sum(weight(p) for p in rows if p["pred"] == c and p["gold"] == c)
        pred_c = sum(weight(p) for p in rows if p["pred"] == c)
        gold_c = sum(weight(p) for p in rows if p["gold"] == c)
        prec = tp / pred_c if pred_c else 0.0
        rec = tp / gold_c if gold_c else None
        f1 = (2 * prec * rec / (prec + rec)) if rec and (prec + rec) else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": gold_c}
    present = [c for c in choices if out[c]["recall"] is not None]
    out["macro_f1"] = sum(out[c]["f1"] for c in present) / max(1, len(present))
    out["macro_accuracy"] = sum(out[c]["recall"] for c in present) / max(1, len(present))
    return out


def margin_bucket(margin) -> str | None:
    if margin is None:
        return None
    m = abs(margin)
    return "close (<=10)" if m <= 10 else ("mid (11-40)" if m <= 40 else "lopsided (>40)")


def bootstrap_ci(rows, fn, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of fn(rows) (rows resampled uniformly; fn applies the weights)."""
    if not rows:
        return None
    rng = random.Random(seed)
    k = len(rows)
    vals = []
    for _ in range(n_boot):
        v = fn([rows[rng.randrange(k)] for _ in range(k)])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    lo = vals[int(alpha / 2 * (len(vals) - 1))]
    hi = vals[int((1 - alpha / 2) * (len(vals) - 1))]
    return [lo, hi]


def mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired correctness (unweighted)."""
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1))
    p = min(1.0, float(Fraction(2 * tail, 2 ** n)))
    return {"a_only": b, "b_only": c, "p_value": p}


def _breakdown(preds, key_fn):
    groups = {}
    for p in preds:
        k = key_fn(p)
        if k is not None:
            groups.setdefault(str(k), []).append(p)
    return {k: {"n": len(v), "accuracy": accuracy(v)} for k, v in sorted(groups.items())}


def reference_baselines(rows, choices=("Yea", "Nay")) -> dict:
    """Accuracy of no-model rules. rows: [{"gold", "meta"}] (meta may carry sample_weight)."""
    out = {}
    for c in choices:
        out[f"always_{c}"] = accuracy([{**r, "pred": c} for r in rows])
    rules = {"party_line": "caucus_majority", "senator_train_majority": "senator_train_majority"}
    for name, field in rules.items():
        have = [r for r in rows if _meta(r).get(field) in choices]
        if not have:
            continue
        pr = [{**r, "pred": _meta(r)[field]} for r in have]
        out[name] = accuracy(pr)
        out[f"{name}_coverage"] = len(have) / len(rows)
        brk = [r for r in pr if _meta(r).get("breaks_with_caucus")]
        if brk:
            out[f"{name}_on_breaks"] = accuracy(brk)
    return out


def metrics(preds, choices, train_majority=None, ci=False, n_boot=1000) -> dict:
    """All metrics for one run. Keeps the keys evaluate.py has always written."""
    n = len(preds)
    weighted = any("sample_weight" in _meta(p) for p in preds)
    pr = prf(preds, choices)

    def counts(field):
        out = {}
        for p in preds:
            out[str(p[field])] = out.get(str(p[field]), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    out = {
        "n": n,
        "weighted": weighted,
        "accuracy": accuracy(preds) if n else 0.0,
        "unweighted_accuracy": sum(p["pred"] == p["gold"] for p in preds) / max(1, n),
        "gold_labels": counts("gold"),
        "pred_labels": counts("pred"),
        "per_label_accuracy": {c: pr[c]["recall"] for c in choices
                               if pr[c]["recall"] is not None},
        "macro_accuracy": pr["macro_accuracy"],
        "macro_f1": pr["macro_f1"],
        "per_label": {c: pr[c] for c in choices},
        "unparsed_rate": sum(p["pred"] is None for p in preds) / max(1, n),
    }
    for c in choices:  # "always say X" baselines
        out[f"always_{c}_accuracy"] = accuracy([{**p, "pred": c} for p in preds]) if n else 0.0
    if train_majority:
        out["train_majority_label"] = train_majority

    brk = [p for p in preds if _meta(p).get("breaks_with_caucus") is True]
    nobrk = [p for p in preds if _meta(p).get("breaks_with_caucus") is False]
    if brk or nobrk:
        out["accuracy_on_breaks"] = accuracy(brk)
        out["accuracy_on_non_breaks"] = accuracy(nobrk)
        out["n_breaks"] = len(brk)
    out["reference"] = reference_baselines(preds, choices)
    out["breakdowns"] = {
        "margin": _breakdown(preds, lambda p: margin_bucket(_meta(p).get("margin"))),
        "party": _breakdown(preds, lambda p: _meta(p).get("party")),
        "seen_in_train": _breakdown(preds, lambda p: _meta(p).get("seen_in_train")),
        "gold": _breakdown(preds, lambda p: p["gold"]),
    }
    if ci and n:
        nay = choices[1] if len(choices) > 1 else choices[0]
        out["ci95"] = {
            "accuracy": bootstrap_ci(preds, accuracy, n_boot),
            "macro_f1": bootstrap_ci(preds, lambda r: prf(r, choices)["macro_f1"], n_boot),
            "macro_accuracy": bootstrap_ci(preds, lambda r: prf(r, choices)["macro_accuracy"],
                                           n_boot),
            f"{nay}_f1": bootstrap_ci(preds, lambda r: prf(r, choices)[nay]["f1"], n_boot),
            "accuracy_on_breaks": bootstrap_ci(brk, accuracy, n_boot) if brk else None,
        }
    return out
