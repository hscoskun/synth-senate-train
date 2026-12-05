"""Metrics and baselines from predictions (pandas only, so laptops can recompute everything).

Definitions are in docs/results.md. In short, per split:
  accuracy, balanced_accuracy (mean recall of Yea and Nay), nll (2-way: -log p(gold) with
  p normalized over Yea/Nay), brier, auc, answer_mass (full-vocabulary probability on the two
  answers); breaks (a break = voting against the caucus majority of the other caucus members):
  accuracy on actual breaks, precision/recall of predicted breaks, predicted vs actual rate;
  baselines on the same rows: always_yea (B1) and caucus_majority (B2; ties count as Yea).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

YEA, NAY = "Yea", "Nay"


def _num(x: Any) -> Any:
    """numpy -> plain Python; NaN/inf -> None (valid JSON)."""
    if isinstance(x, dict):
        return {k: _num(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_num(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _mean(mask_values) -> float | None:
    s = pd.Series(mask_values)
    return float(s.mean()) if len(s) else None


def auc(is_yea, score) -> float | None:
    """Probability that a random Yea example gets a higher p_yea than a random Nay example."""
    y = np.asarray(is_yea, dtype=bool)
    s = np.asarray(score, dtype=float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def break_metrics(df: pd.DataFrame, pred) -> dict:
    if "caucus_majority" not in df:
        return {}
    pred = pd.Series(np.asarray(pred), index=df.index)
    cm = df["caucus_majority"]
    valid = cm.isin([YEA, NAY])
    if not valid.any():
        return {"n": 0}
    gold_break = valid & (df["gold"] != cm)
    pred_break = valid & (pred != cm)
    correct = pred == df["gold"]
    n_breaks, n_pred = int(gold_break.sum()), int(pred_break.sum())
    tp = int((gold_break & pred_break).sum())
    non_break = valid & ~gold_break
    return {
        "n": n_breaks,
        "accuracy_on_breaks": _mean(correct[gold_break]) if n_breaks else None,
        "accuracy_on_non_breaks": _mean(correct[non_break]) if non_break.any() else None,
        "precision": tp / n_pred if n_pred else None,
        "recall": tp / n_breaks if n_breaks else None,
        "predicted_rate": _mean(pred_break[valid]),
        "actual_rate": _mean(gold_break[valid]),
    }


def baselines(df: pd.DataFrame) -> dict:
    out = {"always_yea": _mean(df["gold"] == YEA)}
    if "caucus_majority" in df:
        b2 = df["caucus_majority"].where(df["caucus_majority"].isin([YEA, NAY]), YEA)
        out["caucus_majority"] = _mean(b2 == df["gold"])
    return out


def _recalls(gold: pd.Series, pred) -> tuple[float | None, float | None]:
    correct = pd.Series(np.asarray(pred), index=gold.index) == gold
    r = []
    for c in (YEA, NAY):
        m = gold == c
        r.append(_mean(correct[m]) if m.any() else None)
    return r[0], r[1]


def _balanced(ry, rn) -> float | None:
    vals = [v for v in (ry, rn) if v is not None]
    return sum(vals) / len(vals) if vals else None


def split_metrics(df: pd.DataFrame, short: bool = False) -> dict:
    n = len(df)
    if n == 0:
        return {"n": 0}
    gold, pred = df["gold"], df["pred"]
    is_yea = gold == YEA
    p_gold = np.where(is_yea, df["p_yea"], 1.0 - df["p_yea"])
    ry, rn = _recalls(gold, pred)
    out = {
        "n": n,
        "accuracy": _mean(pred == gold),
        "balanced_accuracy": _balanced(ry, rn),
        "nll": float(-np.log(np.clip(p_gold, 1e-12, 1.0)).mean()),
        "breaks": break_metrics(df, pred),
        "baselines": baselines(df),
    }
    if short:
        return out
    out.update({
        "recall_yea": ry, "recall_nay": rn,
        "brier": float(((df["p_yea"] - is_yea.astype(float)) ** 2).mean()),
        "auc": auc(is_yea, df["p_yea"]),
        "gold_yea_share": _mean(is_yea),
        "pred_yea_share": _mean(pred == YEA),
    })
    if "answer_mass" in df:
        out["answer_mass"] = float(df["answer_mass"].mean())
    return out


def best_threshold(val: pd.DataFrame) -> tuple[float, float]:
    """Threshold t (predict Yea if p_yea >= t) with the highest balanced accuracy on val."""
    p = val["p_yea"].to_numpy(dtype=float)
    y = (val["gold"] == YEA).to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return 0.5, float("nan")
    cands = np.unique(np.concatenate([p, [0.5]]))
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    best_t, best_b = 0.5, -1.0
    for t in cands:  # predicted Yea = p >= t
        k = np.searchsorted(ps, t, side="left")  # examples below t are predicted Nay
        tnr = (~ys[:k]).sum() / n0
        tpr = ys[k:].sum() / n1
        b = (tpr + tnr) / 2
        if b > best_b + 1e-12 or (abs(b - best_b) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_b = float(t), float(b)
    return best_t, best_b


def tuned_threshold(val: pd.DataFrame, test: pd.DataFrame) -> dict | None:
    """A variant whose Yea/Nay threshold is chosen on val (useful for zero-shot runs)."""
    if val.empty or test.empty:
        return None
    t, val_b = best_threshold(val)
    pred = np.where(test["p_yea"] >= t, YEA, NAY)
    ry, rn = _recalls(test["gold"], pred)
    return {"threshold": t, "val_balanced_accuracy": val_b,
            "accuracy": _mean(pd.Series(pred, index=test.index) == test["gold"]),
            "balanced_accuracy": _balanced(ry, rn), "breaks": break_metrics(test, pred)}


def compute_metrics(pred: pd.DataFrame) -> dict:
    out: dict = {"splits": {}}
    for split, df in pred.groupby("split", sort=False):
        out["splits"][split] = split_metrics(df)
    if {"val", "test"} <= set(out["splits"]):
        out["tuned_threshold"] = tuned_threshold(pred[pred["split"] == "val"],
                                                 pred[pred["split"] == "test"])
    if "bioguide_id" in pred and pred["bioguide_id"].nunique() > 1:
        test = pred[pred["split"] == "test"]
        out["by_senator"] = {str(s): split_metrics(g, short=True)
                             for s, g in test.groupby("bioguide_id")}
    return _num(out)


# ---- tables -------------------------------------------------------------------------------

SUMMARY_COLUMNS = ["run", "n", "accuracy", "balanced_accuracy", "nll", "auc", "breaks_n",
                   "breaks_acc", "breaks_precision", "breaks_recall", "B1_always_yea",
                   "B2_caucus"]


def summary_row(run: str, metrics: dict, split: str = "test") -> dict:
    m = (metrics.get("splits") or {}).get(split) or {}
    b, base = m.get("breaks") or {}, m.get("baselines") or {}
    return {"run": run, "n": m.get("n"), "accuracy": m.get("accuracy"),
            "balanced_accuracy": m.get("balanced_accuracy"), "nll": m.get("nll"),
            "auc": m.get("auc"), "breaks_n": b.get("n"),
            "breaks_acc": b.get("accuracy_on_breaks"), "breaks_precision": b.get("precision"),
            "breaks_recall": b.get("recall"), "B1_always_yea": base.get("always_yea"),
            "B2_caucus": base.get("caucus_majority")}


def summary_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def dataset_baselines(rows: list[dict]) -> pd.DataFrame:
    """Per senator, from test labels + meta only (no model): the bar a model has to clear.
    rows: {"bioguide_id", "gold" (the label), "caucus_majority"}."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out = []
    for sen, g in list(df.groupby("bioguide_id")) + [("ALL", df)]:
        valid = g["caucus_majority"].isin([YEA, NAY])
        b2 = g["caucus_majority"].where(valid, YEA)
        out.append({"senator": sen, "n_test": len(g), "yea_share": (g["gold"] == YEA).mean(),
                    "break_rate": (valid & (g["gold"] != g["caucus_majority"])).sum()
                    / max(int(valid.sum()), 1),
                    "B1_always_yea": (g["gold"] == YEA).mean(),
                    "B2_caucus": (b2 == g["gold"]).mean()})
    return pd.DataFrame(out)


def format_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "(nothing to show)"
    return df.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}", na_rep="-")
