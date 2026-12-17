# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas>=2.2", "pyarrow>=15", "pyyaml>=6", "huggingface_hub>=1.0"]
# ///
"""Accuracy by vote type, by Congress, party-break detection and a copy baseline.

Downloads predictions.parquet, metrics.json and run.yaml for each run from the Hugging Face
dataset synth-senate/results, and the test splits and votes table from synth-senate/data
(into the Hugging Face cache). Uses only rows with split == "test", and writes CSV and
LaTeX tables to analysis/vote_type/tables/.

    uv run analysis/vote_type/vote_type_accuracy.py [--revision <commit>]
        [--data-revision <commit>] [--out <dir>]

See analysis/vote_type/README.md.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
REPO_ID = "synth-senate/results"
DATA_REPO_ID = "synth-senate/data"
SECTION = "EARLIER VOTES ON THIS MEASURE (newest first)\n"

# bioguide_id -> (run ID prefix, name used in the report tables)
SENATORS = {
    "K000383": ("saliha", "King"),
    "S001181": ("saliha", "Shaheen"),
    "C001095": ("saliha", "Cotton"),
    "C001035": ("nikolai", "Collins"),
    "W000805": ("nikolai", "Warner"),
    "B001261": ("nikolai", "Barrasso"),
}
# condition -> run ID suffix
CONDITIONS = {"zeroshot": "zeroshot", "lora": "lora__s0"}


def run_id(senator: str, condition: str) -> str:
    owner = SENATORS[senator][0]
    return f"S1-118-{owner}-{senator}__{CONDITIONS[condition]}"


def load_groups(path: Path) -> tuple[dict[str, str], list[str], str]:
    cfg = yaml.safe_load(path.read_text())
    mapping = {q: g for g, qs in cfg["groups"].items() for q in qs}
    if len(mapping) != sum(len(qs) for qs in cfg["groups"].values()):
        raise ValueError(f"{path}: a question is listed in more than one group")
    return mapping, cfg["order"], cfg["other"]


def fetch(run: str, revision: str) -> tuple[pd.DataFrame, dict, dict]:
    def get(name: str) -> str:
        return hf_hub_download(
            REPO_ID, f"runs/{run}/{name}", repo_type="dataset", revision=revision
        )

    preds = pd.read_parquet(get("predictions.parquet"))
    metrics = json.loads(Path(get("metrics.json")).read_text())
    run_cfg = yaml.safe_load(Path(get("run.yaml")).read_text())
    return preds, metrics, run_cfg


def fetch_earlier(senator: str, revision: str, positions: pd.Series) -> pd.DataFrame:
    """Per test example: whether the prompt shows an earlier vote on the same measure, and
    the senator's position on the newest such vote (same_measure_vote_ids is newest first,
    the order the prompt prints them)."""
    owner = SENATORS[senator][0]
    path = hf_hub_download(
        DATA_REPO_ID,
        f"datasets/S1-118-{owner}-{senator}/test.jsonl",
        repo_type="dataset",
        revision=revision,
    )
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        ids = r["meta"]["same_measure_vote_ids"] or []
        if (SECTION in user) != bool(ids):
            raise ValueError(f"{r['id']}: prompt section and same_measure_vote_ids disagree")
        rows[r["id"]] = {
            "label": r["label"],
            "has_earlier": bool(ids),
            "earlier_position": positions.get((ids[0], senator)) if ids else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def prepare(df: pd.DataFrame, mapping: dict[str, str], other: str) -> pd.DataFrame:
    t = df[df["split"] == "test"].copy()
    if not (t["correct"] == (t["gold"] == t["pred"])).all():
        raise ValueError("`correct` does not equal gold == pred")
    if not t["caucus_majority"].isin(["Yea", "Nay", "tie"]).all():
        raise ValueError("unexpected caucus_majority value")
    tie = t["caucus_majority"] == "tie"
    if not (t["breaks_with_caucus"].isna() == tie).all():
        raise ValueError("breaks_with_caucus is not null exactly on caucus ties")
    t["tie"] = tie
    # B2 (party line): predict the caucus majority; on a caucus tie, predict Yea.
    t["b2_correct"] = t["gold"] == t["caucus_majority"].replace("tie", "Yea")
    # Breaks are undefined on ties; those rows are left out of all break metrics.
    t["real_break"] = t["breaks_with_caucus"].astype("boolean")
    t["pred_break"] = (t["pred"] != t["caucus_majority"]).where(~tie)
    t["group"] = t["question"].map(mapping).fillna(other)
    return t


def acc(s: pd.Series) -> float | None:
    return float(s.mean()) if len(s) else None


def sanity_table(data, metrics) -> pd.DataFrame:
    rows = []
    for (s, c), t in data.items():
        m = metrics[(s, c)]["splits"]["test"]
        rows.append(
            {
                "run_id": run_id(s, c),
                "n_test": len(t),
                "n_tie": int(t["tie"].sum()),
                "model_acc": acc(t["correct"]),
                "metrics_json_acc": m["accuracy"],
                "b2_acc": acc(t["b2_correct"]),
                "metrics_json_b2": m["baselines"]["caucus_majority"],
            }
        )
    out = pd.DataFrame(rows)
    out["matches_metrics_json"] = ((out["model_acc"] - out["metrics_json_acc"]).abs() < 1e-9) & (
        (out["b2_acc"] - out["metrics_json_b2"]).abs() < 1e-9
    )
    return out


def group_table(data, order) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, coverage = [], []
    for (s, c), t in data.items():
        for g in order:
            gt = t[t["group"] == g]
            rows.append(
                {
                    "senator": s,
                    "condition": c,
                    "group": g,
                    "n": len(gt),
                    "model_acc": acc(gt["correct"]),
                    "b2_acc": acc(gt["b2_correct"]),
                    "n_tie": int(gt["tie"].sum()),
                    "n_real_breaks": int(gt["real_break"].sum()),
                }
            )
        sub = pd.DataFrame(rows[-len(order) :])
        coverage.append(
            {
                "senator": s,
                "condition": c,
                "n_test": len(t),
                "n_in_groups": int(sub["n"].sum()),
                "model_acc_reproduced": round((sub["n"] * sub["model_acc"].fillna(0)).sum())
                == int(t["correct"].sum()),
                "b2_acc_reproduced": round((sub["n"] * sub["b2_acc"].fillna(0)).sum())
                == int(t["b2_correct"].sum()),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def congress_table(data, order) -> pd.DataFrame:
    rows = []
    for (s, c), t in data.items():
        for cong in sorted(t["congress"].unique()):
            for g in order:
                gt = t[(t["congress"] == cong) & (t["group"] == g)]
                if gt.empty:
                    continue
                nt = gt[~gt["tie"]]
                rows.append(
                    {
                        "senator": s,
                        "condition": c,
                        "congress": int(cong),
                        "group": g,
                        "n": len(gt),
                        "model_acc": acc(gt["correct"]),
                        "gold_yea": acc(gt["gold"] == "Yea"),
                        "pred_yea": acc(gt["pred"] == "Yea"),
                        "caucus_majority_yea": acc(nt["caucus_majority"] == "Yea"),
                        "b2_acc": acc(gt["b2_correct"]),
                        "n_tie": int(gt["tie"].sum()),
                    }
                )
    return pd.DataFrame(rows)


def break_table(data) -> pd.DataFrame:
    rows = []
    for (s, c), t in data.items():
        nt = t[~t["tie"]]
        pb, rb = nt["pred_break"].astype(bool), nt["real_break"].astype(bool)
        tp = int((pb & rb).sum())
        rows.append(
            {
                "senator": s,
                "condition": c,
                "n": len(nt),
                "pred_break_rate": acc(pb),
                "real_break_rate": acc(rb),
                "n_pred_breaks": int(pb.sum()),
                "n_real_breaks": int(rb.sum()),
                "true_positives": tp,
                "break_recall": tp / rb.sum() if rb.sum() else None,
                "break_precision": tp / pb.sum() if pb.sum() else None,
            }
        )
    return pd.DataFrame(rows)


def f2(x: float) -> str:
    return f"{x:.2f}"


def votetype_latex(groups: pd.DataFrame, data, order) -> tuple[pd.DataFrame, str]:
    vt = groups[groups["condition"] == "lora"][["senator", "group", "n", "model_acc", "b2_acc"]]
    vt = vt.rename(columns={"senator": "bioguide_id", "model_acc": "lora_acc"})
    vt.insert(0, "senator", vt["bioguide_id"].map(lambda s: SENATORS[s][1]))
    vt["lora_beats_b2"] = vt["lora_acc"] > vt["b2_acc"]
    # Bold where LoRA is higher in the printed (two-decimal) values.
    vt["bold"] = [float(f2(a)) > float(f2(b)) for a, b in zip(vt["lora_acc"], vt["b2_acc"])]
    names = [SENATORS[s][1] for s in SENATORS]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(names) + "}",
        r"\toprule",
        "Vote type & " + " & ".join(names) + r" \\",
        r"\midrule",
    ]
    for g in order:
        cells = []
        for s in SENATORS:
            r = vt[(vt["bioguide_id"] == s) & (vt["group"] == g)].iloc[0]
            lora = rf"\textbf{{{f2(r.lora_acc)}}}" if r.bold else f2(r.lora_acc)
            cells.append(f"{lora} / {f2(r.b2_acc)}")
        lines.append(f"{g} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\midrule",
        "$n$ & " + " & ".join(str(len(data[(s, "lora")])) for s in SENATORS) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        (
            r"\caption{Test accuracy by vote type: LoRA fine-tuning vs. party-line baseline (B2). "
            r"Bold marks groups where LoRA beats B2.}"
        ),
        r"\label{tab:votetype}",
        r"\end{table*}",
        "",
    ]
    return vt, "\n".join(lines)


def n_range(mj: pd.DataFrame, cong: int) -> str:
    n = mj.loc[mj["congress"] == cong, "n"]
    return f"{n.min()}--{n.max()}" if n.min() != n.max() else str(n.min())


def majority_caption(mj: pd.DataFrame) -> str:
    return (
        r"\caption{Cloture-vote test accuracy by Congress: base-model zero-shot (ZS), "
        r"LoRA fine-tuning and party-line baseline (B2). "
        f"Cloture votes per senator: $n$ = {n_range(mj, 118)} (118th), "
        f"{n_range(mj, 119)} (119th).}}"
    )


def majority_latex(congress: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    cl = congress[congress["group"] == "Cloture"]
    rows = []
    for s in SENATORS:
        for cong in (118, 119):
            sel = cl[(cl["senator"] == s) & (cl["congress"] == cong)].set_index("condition")
            rows.append(
                {
                    "senator": SENATORS[s][1],
                    "bioguide_id": s,
                    "congress": cong,
                    "n": int(sel.loc["lora", "n"]),
                    "zeroshot_acc": sel.loc["zeroshot", "model_acc"],
                    "lora_acc": sel.loc["lora", "model_acc"],
                    "b2_acc": sel.loc["lora", "b2_acc"],
                }
            )
    mj = pd.DataFrame(rows)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{118th Congress} & \multicolumn{3}{c}{119th Congress} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Senator & ZS & LoRA & B2 & ZS & LoRA & B2 \\",
        r"\midrule",
    ]
    for s in SENATORS:
        cells = []
        for cong in (118, 119):
            r = mj[(mj["bioguide_id"] == s) & (mj["congress"] == cong)].iloc[0]
            cells += [f2(r.zeroshot_acc), f2(r.lora_acc), f2(r.b2_acc)]
        lines.append(f"{SENATORS[s][1]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        majority_caption(mj),
        r"\label{tab:majority}",
        r"\end{table}",
        "",
    ]
    return mj, "\n".join(lines)


def add_copy(data, earlier) -> list[str]:
    """Copy baseline: the senator's position on the newest earlier vote, else Yea."""
    problems = []
    for (s, c), t in data.items():
        e = earlier[s]
        if set(e.index) != set(t["id"]):
            problems.append(f"{run_id(s, c)}: test ids differ from the test split")
            continue
        e = e.reindex(t["id"])
        if not (e["label"].to_numpy() == t["gold"].to_numpy()).all():
            problems.append(f"{run_id(s, c)}: gold differs from the test split label")
        t["has_earlier"] = e["has_earlier"].to_numpy()
        t["earlier_position"] = e["earlier_position"].to_numpy()
        t["copy_pred"] = t["earlier_position"].where(t["has_earlier"], "Yea")
        t["copy_correct"] = t["gold"] == t["copy_pred"]
    return problems


def copy_tables(data, order) -> dict[str, pd.DataFrame]:
    def accs(lora: pd.DataFrame, zs: pd.DataFrame) -> dict:
        return {
            "n": len(lora),
            "copy_acc": acc(lora["copy_correct"]),
            "b2_acc": acc(lora["b2_correct"]),
            "zeroshot_acc": acc(zs["correct"]),
            "lora_acc": acc(lora["correct"]),
        }

    overall, by_group, no_earlier, share = [], [], [], []
    for s in SENATORS:
        name = SENATORS[s][1]
        lo = data[(s, "lora")].set_index("id")
        zs = data[(s, "zeroshot")].set_index("id").reindex(lo.index)
        earlier = lo.loc[lo["has_earlier"], "earlier_position"]
        overall.append(
            {
                "senator": name,
                **accs(lo, zs),
                "n_with_earlier": int(lo["has_earlier"].sum()),
                "n_earlier_not_yea_nay": int((~earlier.isin(["Yea", "Nay"])).sum()),
            }
        )
        ne = ~lo["has_earlier"]
        no_earlier.append({"senator": name, **accs(lo[ne], zs[ne])})
        for g in order:
            sel = lo["group"] == g
            by_group.append({"senator": name, "group": g, **accs(lo[sel], zs[sel])})
            share.append(
                {
                    "senator": name,
                    "group": g,
                    "n": int(sel.sum()),
                    "share_with_earlier": acc(lo.loc[sel, "has_earlier"]),
                }
            )
    share = pd.DataFrame(share)
    mean = share.groupby("group", sort=False)["share_with_earlier"].mean().reset_index()
    share = pd.concat([share, mean.assign(senator="mean over senators")], ignore_index=True)
    return {
        "copy_baseline_overall": pd.DataFrame(overall),
        "copy_baseline_by_group": pd.DataFrame(by_group),
        "no_earlier_vote": pd.DataFrame(no_earlier),
        "same_measure_share": share,
    }


def copy_latex(overall: pd.DataFrame, no_earlier: pd.DataFrame) -> str:
    cols = [
        ("copy_acc", "Copy"),
        ("b2_acc", "B2"),
        ("zeroshot_acc", "Zero-shot"),
        ("lora_acc", "LoRA"),
    ]
    allv, noe = overall.set_index("senator"), no_earlier.set_index("senator")
    names = [SENATORS[s][1] for s in SENATORS]
    share = (noe.loc[names, "n"] / allv.loc[names, "n"]).mean()
    k = len(cols)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "c" * (2 * k) + "}",
        r"\toprule",
        rf" & \multicolumn{{{k}}}{{c}}{{All votes}} & \multicolumn{{{k}}}{{c}}{{No earlier vote}} \\",
        rf"\cmidrule(lr){{2-{k + 1}}} \cmidrule(lr){{{k + 2}-{2 * k + 1}}}",
        "Senator & " + " & ".join([h for _, h in cols] * 2) + r" \\",
        r"\midrule",
    ]
    for name in names:
        cells = [f2(allv.loc[name, c]) for c, _ in cols] + [f2(noe.loc[name, c]) for c, _ in cols]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        (
            r"\caption{Test accuracy of the copy baseline (senator's own earlier vote on the same "
            r"measure, else Yea), party-line baseline (B2), base zero-shot and LoRA, on all votes "
            r"and on votes whose prompt contains no earlier vote on the same measure. "
            r"B2 uses the caucus's votes on the same roll call, which the models do not see. "
            rf"Votes with no earlier vote are about {round(100 * share)}\% of each senator's "
            r"test votes.}"
        ),
        r"\label{tab:copy}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--revision", default="main", help="HF commit or branch of " + REPO_ID)
    ap.add_argument(
        "--data-revision", default="main", help="HF commit or branch of " + DATA_REPO_ID
    )
    ap.add_argument("--groups", type=Path, default=HERE / "groups.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "tables")
    args = ap.parse_args()

    # Pin every download to one commit, so all runs come from the same snapshot.
    api = HfApi()
    sha = api.dataset_info(REPO_ID, revision=args.revision).sha
    data_sha = api.dataset_info(DATA_REPO_ID, revision=args.data_revision).sha
    mapping, order, other = load_groups(args.groups)
    data, metrics, data_revs = {}, {}, {}
    for s in SENATORS:
        for c in CONDITIONS:
            preds, metrics[(s, c)], run_cfg = fetch(run_id(s, c), sha)
            data[(s, c)] = prepare(preds, mapping, other)
            data_revs[run_id(s, c)] = run_cfg["dataset"]["revision"]

    votes_path = hf_hub_download(
        DATA_REPO_ID, "processed/votes/votes.parquet", repo_type="dataset", revision=data_sha
    )
    positions = pd.read_parquet(votes_path).set_index(["vote_id", "bioguide_id"])["position"]
    earlier = {s: fetch_earlier(s, data_sha, positions) for s in SENATORS}

    sanity = sanity_table(data, metrics)
    groups, coverage = group_table(data, order)
    congress = congress_table(data, order)
    breaks = break_table(data)
    votetype, votetype_tex = votetype_latex(groups, data, order)
    majority, majority_tex = majority_latex(congress)

    problems = add_copy(data, earlier)
    wrong_rev = sorted(r for r, rev in data_revs.items() if rev != data_sha)
    if wrong_rev:
        problems.append(f"runs not made from {DATA_REPO_ID}@{data_sha}: {', '.join(wrong_rev)}")
    if not sanity["matches_metrics_json"].all():
        problems.append("accuracy or B2 differs from metrics.json")
    if not (coverage["n_in_groups"] == coverage["n_test"]).all():
        problems.append("the groups do not cover every test vote")
    if not (coverage["model_acc_reproduced"] & coverage["b2_acc_reproduced"]).all():
        problems.append("group accuracies do not add up to the overall accuracy")
    if problems:
        print(sanity.round(4).to_string(index=False))
        raise SystemExit("CHECK FAILED (nothing written): " + "; ".join(problems))
    copies = copy_tables(data, order)
    copy_tex = copy_latex(copies["copy_baseline_overall"], copies["no_earlier_vote"])

    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(
        [
            {"run_id": run_id(s, c), "bioguide_id": s, "senator": SENATORS[s][1], "condition": c}
            for s in SENATORS
            for c in CONDITIONS
        ]
    ).assign(hf_repo=REPO_ID, hf_revision=sha, data_repo=DATA_REPO_ID, data_revision=data_sha)
    tables = {
        "runs": runs,
        "sanity_check": sanity,
        "coverage_check": coverage,
        "accuracy_by_vote_type": groups,
        "congress_by_group": congress,
        "break_detection": breaks,
        "votetype_table": votetype,
        "majority_table": majority,
        **copies,
    }
    for name, df in tables.items():
        df.round(4).to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "votetype_table.tex").write_text(votetype_tex)
    (args.out / "majority_table.tex").write_text(majority_tex)
    (args.out / "copy_table.tex").write_text(copy_tex)

    print(f"{REPO_ID} @ {sha}\n{DATA_REPO_ID} @ {data_sha}")
    print(sanity.round(4).to_string(index=False))
    print(f"\nwrote {len(tables)} CSV + 3 .tex files to {args.out}")


if __name__ == "__main__":
    main()
