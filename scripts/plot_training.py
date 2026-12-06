"""Plot training and validation curves from run_sft.py's train_log.jsonl.

Two panels sharing the step axis:
  top     training loss per step, plus validation loss at each eval step (same unit: mean NLL
          per answer token, so they share one y-axis)
  bottom  validation accuracy at each eval step, with the chosen best step marked

Example:
    uvx --with matplotlib python scripts/plot_training.py results/G1-118-balanced/sft
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated default palette)
INK, INK_2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="folder with train_log.jsonl (and best/best.json)")
    ap.add_argument("--out", default=None, help="default: <run_dir>/training_curves.png")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(args.run_dir)
    rows = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines() if x.strip()]
    train = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    val = [(r["step"], r["val_loss"], r["val_acc"]) for r in rows if "val_acc" in r]
    best = None
    if (run / "best" / "best.json").exists():
        best = json.loads((run / "best" / "best.json").read_text())["step"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ts, tl = zip(*train)
    ax1.plot(ts, tl, color=BLUE, linewidth=2, label="Training loss (each step)")
    vs, vl, va = zip(*val)
    ax1.plot(vs, vl, color=ORANGE, linewidth=2, linestyle="--", marker="o", markersize=8,
             markeredgecolor="white", markeredgewidth=2, label="Validation loss")
    ax1.set_ylabel("Loss (NLL per answer token)")
    ax1.set_ylim(bottom=0)
    ax1.legend(frameon=False, loc="upper right")
    # direct labels at the line ends
    ax1.annotate("train", (ts[-1], tl[-1]), xytext=(6, 0), textcoords="offset points",
                 va="center", color=INK_2)
    ax1.annotate("val", (vs[-1], vl[-1]), xytext=(6, 0), textcoords="offset points",
                 va="center", color=INK_2)

    ax2.plot(vs, [100 * a for a in va], color=ORANGE, linewidth=2, linestyle="--", marker="o",
             markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax2.set_ylabel("Validation accuracy (%)")
    ax2.set_xlabel("Optimizer step")
    if best is not None:
        for ax in (ax1, ax2):
            ax.axvline(best, color=INK_2, linewidth=1, linestyle=":")
        # top of the loss panel, beside the marker line (the legend sits at the far right)
        ax1.annotate(f"saved best: step {best}", (best, 1), xycoords=("data", "axes fraction"),
                     xytext=(6, -12), textcoords="offset points", color=INK_2)
    # start label: below the point if the curve rises from it, above if it falls
    up = len(va) > 1 and va[1] > va[0]
    ax2.annotate(f"before training: {100 * va[0]:.1f}%", (vs[0], 100 * va[0]),
                 xytext=(8, -14 if up else 6), textcoords="offset points", color=INK_2)
    lo, hi = min(va), max(va)
    ax2.set_ylim(100 * lo - 2, 100 * hi + 2)

    cfg = {}
    if (run / "config.json").exists():
        cfg = json.loads((run / "config.json").read_text())
    title = args.title or f"Training curves: {run.parent.name}/{run.name}"
    sub = ""
    if cfg:
        sub = (f"LoRA r={cfg.get('lora_r')}, lr {cfg.get('lr')}, {cfg.get('epochs')} epoch{'' if cfg.get('epochs') == 1 else 's'}, "
               f"batch {cfg.get('batch_size')}; val = {cfg.get('max_val')} examples")
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold", y=0.98)
    if sub:
        fig.text(0.125, 0.925, sub, color=INK_2, fontsize=9)

    out = Path(args.out) if args.out else run / "training_curves.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
