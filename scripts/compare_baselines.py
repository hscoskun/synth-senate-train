"""Combine several eval runs on the same sample into one report (report.md + report.json).

Each run is a folder with predictions.jsonl (from evaluate.py or generate_eval.py). Metrics are
recomputed from the predictions so every run is treated the same way.

Example:
    python scripts/compare_baselines.py --sample data/G1-test-sample-2k \
        --runs B-lp=results/baselines/B-lp B-direct=results/baselines/B-direct \
               B-cot=results/baselines/B-cot \
        --out results/baselines
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senate_train.metrics import mcnemar, metrics  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def pct(v, ci=None):
    if v is None:
        return "–"
    s = f"{100 * v:.1f}"
    if ci:
        s += f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return s


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cot_examples(preds, k_chars=1500):
    gen = [p for p in preds if p.get("raw_output")]
    picks = []
    for label, cond in [("correct", lambda p: p["correct"]),
                        ("wrong", lambda p: not p["correct"]),
                        ("party break", lambda p: (p.get("meta") or {}).get("breaks_with_caucus"))]:
        cand = [p for p in gen if cond(p) and p not in [x for _, x in picks]]
        if cand:
            picks.append((label, cand[0]))
    out = []
    for label, p in picks:
        m = p.get("meta") or {}
        text = p["raw_output"].strip()
        if len(text) > k_chars:
            text = text[:k_chars] + " […]"
        out.append(f"**{label}**: `{p['id']}`, {m.get('party')}-{m.get('state')}, "
                   f"{m.get('question')}; gold {p['gold']}, pred {p['pred']}\n\n"
                   + "\n".join("> " + line for line in text.splitlines()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--sample", default=None, help="folder from make_eval_sample.py")
    ap.add_argument("--choices", default="Yea,Nay")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    choices = [c.strip() for c in args.choices.split(",")]
    nay = choices[1]

    runs, run_meta = {}, {}
    for spec in args.runs:
        name, d = spec.split("=", 1)
        runs[name] = read_jsonl(Path(d) / "predictions.jsonl")
        mpath = Path(d) / "metrics.json"
        run_meta[name] = json.loads(mpath.read_text()) if mpath.exists() else {}

    ids = [{p["id"] for p in v} for v in runs.values()]
    common = set.intersection(*ids)
    if any(len(s) != len(common) for s in ids):
        print(f"WARNING: runs cover different rows; comparing on the {len(common)} shared ones")
    for name in runs:
        runs[name] = sorted((p for p in runs[name] if p["id"] in common), key=lambda p: p["id"])

    res = {name: metrics(preds, choices, ci=True, n_boot=args.n_boot)
           for name, preds in runs.items()}
    for name in res:
        for k in ("mean_gen_tokens", "hit_max_new_tokens", "rows_scored_exactly", "seconds",
                  "n_prompts_truncated", "prompt_tokens"):
            if k in run_meta[name]:
                res[name][k] = run_meta[name][k]

    sample_meta = full_ref = None
    if args.sample:
        sp = Path(args.sample)
        if (sp / "sample_meta.json").exists():
            sample_meta = json.loads((sp / "sample_meta.json").read_text())
        if (sp / "full_test_reference.json").exists():
            full_ref = json.loads((sp / "full_test_reference.json").read_text())

    pairs = {f"{a} vs {b}": mcnemar([p["correct"] for p in runs[a]],
                                    [p["correct"] for p in runs[b]])
             for a, b in combinations(runs, 2)}

    any_m = next(iter(res.values()))
    md = [f"# Baselines: {args.model}, no training", ""]
    if sample_meta:
        g = sample_meta["groups"]
        md += [f"Data: `{sample_meta.get('dataset_name')}` {sample_meta['split']} split, "
               f"seeded sample of **{sample_meta['n_written']}** votes "
               f"({g['breaks']['sampled']} party breaks over-sampled from "
               f"{g['breaks']['population']}; {g['no_breaks']['sampled']} others from "
               f"{g['no_breaks']['population']}), {sample_meta['senators_in_sample']} senators, "
               f"seed {sample_meta['seed']}.", ""]
    wtxt = ("**weighted** back to the full split (inverse sampling probability)"
            if any_m["weighted"] else "unweighted")
    md += [f"Metrics are {wtxt}, in %, with bootstrap 95% CIs. A generation that cannot "
           "be parsed counts as wrong.",
           "", "## Main results", ""]
    rows = []
    for name, m in res.items():
        ci = m.get("ci95", {})
        rows.append([f"**{name}**", pct(m["accuracy"], ci.get("accuracy")),
                     pct(m["macro_accuracy"], ci.get("macro_accuracy")),
                     pct(m["macro_f1"], ci.get("macro_f1")),
                     pct(m["per_label"][nay]["f1"], ci.get(f"{nay}_f1")),
                     pct(m.get("accuracy_on_breaks"), ci.get("accuracy_on_breaks")),
                     pct(m["unparsed_rate"]),
                     f"{m['mean_gen_tokens']:.0f}" if "mean_gen_tokens" in m else "–"])
    md.append(table(["Condition", "Accuracy", "Balanced acc.", "Macro-F1", f"{nay} F1",
                     "Acc. on party breaks", "Unparsed", "Mean gen. tokens"], rows))

    md += ["", "## Reference rules (no model)", ""]
    ref_rows = []
    sref = any_m["reference"]
    names = [("always_Yea", "Always Yea"), ("always_Nay", "Always Nay"),
             ("party_line", "Party line (caucus majority)"),
             ("senator_train_majority", "Senator's majority vote in train")]
    for key, label in names:
        ref_rows.append([label, pct(sref.get(key)), pct(sref.get(f"{key}_on_breaks")),
                         pct((full_ref or {}).get(key)),
                         pct((full_ref or {}).get(f"{key}_on_breaks"))])
    md.append(table(["Rule", "Sample acc.", "Sample acc. on breaks", "Full split acc.",
                     "Full split acc. on breaks"], ref_rows))
    md += ["", "Party line is wrong on every party break by definition. On those votes, "
           "anything above 0% is signal beyond party.", ""]

    md += ["## Per-label results", ""]
    lab_rows = []
    for name, m in res.items():
        for c in choices:
            pl = m["per_label"][c]
            lab_rows.append([name, c, pct(pl["precision"]), pct(pl["recall"]), pct(pl["f1"])])
    md.append(table(["Condition", "Label", "Precision", "Recall", "F1"], lab_rows))
    md += ["", "Predicted label counts (unweighted): " + "; ".join(
        f"{n}: {m['pred_labels']}" for n, m in res.items()), ""]

    for bname, title in [("margin", "By vote margin"), ("party", "By party"),
                         ("seen_in_train", "Senator seen in train")]:
        order = ["close (<=10)", "mid (11-40)", "lopsided (>40)"]
        keys = sorted({k for m in res.values() for k in m["breakdowns"].get(bname, {})},
                      key=lambda k: (order.index(k) if k in order else len(order), k))
        if not keys:
            continue
        md += [f"## {title}", ""]
        hdr = ["Condition"] + [f"{k} (n={any_m['breakdowns'][bname].get(k, {}).get('n', 0)})"
                               for k in keys]
        md.append(table(hdr, [[n] + [pct(m["breakdowns"][bname].get(k, {}).get("accuracy"))
                                     for k in keys] for n, m in res.items()]))
        md.append("")

    md += ["## Paired comparison (McNemar, unweighted)", ""]
    md.append(table(["Pair", "Only first correct", "Only second correct", "p-value"],
                    [[k, v["a_only"], v["b_only"], f"{v['p_value']:.3g}"]
                     for k, v in pairs.items()]))

    for name, preds in runs.items():
        ex = cot_examples(preds) if any(p.get("n_gen_tokens", 0) > 20 for p in preds) else []
        if ex:
            m = res[name]
            md += ["", f"## Sample outputs: {name}", "",
                   f"Mean {m.get('mean_gen_tokens', 0):.0f} generated tokens; "
                   f"{m.get('hit_max_new_tokens', 0)} hit the token limit.", ""]
            md += [e + "\n" for e in ex]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "report.json").write_text(json.dumps(
        {"model": args.model, "sample": sample_meta, "full_split_reference": full_ref,
         "n_compared": len(common), "runs": res, "mcnemar": pairs}, indent=2))
    print(f"wrote {out / 'report.md'} and {out / 'report.json'}")


if __name__ == "__main__":
    main()
