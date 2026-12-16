"""Average accuracy of the weighted and balanced G1-118 2k test samples per run.

Each run's score is the mean of its weighted-2k accuracy (weighted back to the full test split)
and its balanced-2k accuracy (unweighted). 95% CIs and p-values come from a bootstrap that
resamples each sample separately; the two samples share some votes, so the CIs are slightly
too narrow.

Run from the repo root:
    python3 scripts/average_reports.py
Writes results/G1-118-8010/report-base-average.json and prints Markdown tables.
"""

import json
from pathlib import Path

import numpy as np

R = Path("results")
RUNS = {  # name: (weighted-2k dir, balanced-2k dir)
    "B-lp": ("baselines/B-lp", "balanced/B-lp"),
    "B-cot": ("baselines/B-cot", "balanced/B-cot"),
    "B-lp-base": ("baselines/B-lp-base", "balanced/B-lp-base"),
    "B-cot-base": ("baselines/B-cot-base", "balanced/B-cot-base"),
    "run1": ("G1-118-balanced/T-lp-weighted", "G1-118-balanced/T-lp"),
    "run2": ("G1-118-8010/T-lp-weighted", "G1-118-8010/T-lp-balanced"),
    "run3": ("baselines/T-lp-base-g1-8010", "balanced/T-lp-base-g1-8010"),
}
PAIRS = [("run3", "run2"), ("run3", "run1"), ("run3", "B-lp"), ("run2", "B-lp"),
         ("run3", "B-lp-base"), ("B-lp-base", "B-lp"), ("B-cot-base", "B-lp-base")]
N_BOOT = 5000


def load(d):
    """(ids, correct, is_break) sorted by id."""
    with open(R / d / "predictions.jsonl") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda x: x["id"])
    correct = np.array([x["pred"] == x["gold"] for x in rows], float)
    breaks = np.array([bool(x["meta"]["breaks_with_caucus"]) for x in rows])
    return [x["id"] for x in rows], correct, breaks


def sample_weights(report_json):
    """Inverse sampling-probability weights per group, from compare_baselines' report.json."""
    groups = json.loads(Path(report_json).read_text())["sample"]["groups"]
    return groups["breaks"]["weight"], groups["no_breaks"]["weight"]


def main():
    data = {k: (load(w), load(b)) for k, (w, b) in RUNS.items()}
    (ids_w, _, brw), (ids_b, _, brb) = data["B-lp"]
    for k, (w, b) in data.items():
        assert w[0] == ids_w and b[0] == ids_b, f"{k}: different votes than B-lp"

    w_break, w_other = sample_weights(R / "G1-118-8010/report-base-weighted/report.json")
    ww = np.where(brw, w_break, w_other)

    def avg_acc(cw, cb, iw, ib):
        return 0.5 * ((cw[iw] * ww[iw]).sum() / ww[iw].sum() + cb[ib].mean())

    rng = np.random.default_rng(0)
    boot_w = rng.integers(0, len(ww), (N_BOOT, len(ww)))
    boot_b = rng.integers(0, len(brb), (N_BOOT, len(brb)))
    all_w, all_b = np.arange(len(ww)), np.arange(len(brb))

    out, boot = {}, {}
    print("| Run | Avg accuracy | Weighted 2k | Balanced 2k | Avg on party breaks |")
    print("|---|---|---|---|---|")
    for k, ((_, cw, _), (_, cb, _)) in data.items():
        boot[k] = np.array([avg_acc(cw, cb, boot_w[i], boot_b[i]) for i in range(N_BOOT)])
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        out[k] = {
            "avg_accuracy": avg_acc(cw, cb, all_w, all_b),
            "ci95": [lo, hi],
            "weighted": (cw * ww).sum() / ww.sum(),
            "balanced": cb.mean(),
            "avg_on_breaks": 0.5 * (cw[brw].mean() + cb[brb].mean()),
        }
        o = out[k]
        print(f"| {k} | {100 * o['avg_accuracy']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] "
              f"| {100 * o['weighted']:.1f} | {100 * o['balanced']:.1f} "
              f"| {100 * o['avg_on_breaks']:.1f} |")

    print("\n| Pair | Difference | 95% CI | bootstrap p |")
    print("|---|---|---|---|")
    for a, b in PAIRS:
        db = boot[a] - boot[b]
        lo, hi = np.percentile(db, [2.5, 97.5])
        p = min(1.0, 2 * min((db <= 0).mean(), (db >= 0).mean()))
        diff = out[a]["avg_accuracy"] - out[b]["avg_accuracy"]
        out[f"{a} - {b}"] = {"diff": diff, "ci95": [lo, hi], "p": p}
        p_txt = f"< {2 / N_BOOT:.4f}" if p == 0 else f"{p:.3g}"
        print(f"| {a} − {b} | {100 * diff:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p_txt} |")

    dest = R / "G1-118-8010/report-base-average.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
