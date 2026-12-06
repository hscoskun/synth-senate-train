"""Draw a fixed, stratified evaluation sample from a large make-dataset test split.

The full G1 test split (~123k votes, ~4 GB) is too expensive to run through an 8B model with
long prompts, especially with chain-of-thought generation. This script streams the split and
writes a small, reproducible sample that every baseline condition shares.

Design:
  * Votes where the senator broke with their caucus are rare (~5%), so they are over-sampled to
    --break-share of the sample (default 20%) to get a usable accuracy estimate on them.
  * Within each group (break / no break), the sample is spread over senators in proportion to
    their number of test votes (largest-remainder rounding), then drawn at random.
  * Every sampled row gets meta.sample_weight = N_group / n_group, so weighted metrics estimate
    the full-test-set numbers.
  * meta.seen_in_train (senator has train examples) and meta.senator_train_majority (their most
    common train vote) are added for breakdowns / reference baselines.

Writes to --out (file names follow --split, so train/val/test samples can share one folder):
  <split>.jsonl                   the sampled rows (same format as the source)
  sample_meta.json                sizes, seed, per-group weights, source info
                                  (sample_meta_<split>.json for splits other than test)
  full_test_reference.json        no-model baselines (always-Yea, party line, ...) on the FULL split
                                  (full_<split>_reference.json for splits other than test)

Example:
  python scripts/make_eval_sample.py --src ../synth-senate/data/datasets/G1-serra-all \
      --n 2000 --seed 0 --out data/G1-test-sample-2k
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senate_train.metrics import reference_baselines  # noqa: E402

_LABEL_RE = re.compile(r'"label":\s*"([^"]+)"')
_BIOGUIDE_RE = re.compile(r'"bioguide_id":\s*"([^"]+)"')


def allocate(sizes: dict, n: int) -> dict:
    """Split n over keys in proportion to sizes (largest remainder). Never exceeds a size."""
    total = sum(sizes.values())
    if total == 0 or n <= 0:
        return {k: 0 for k in sizes}
    n = min(n, total)
    exact = {k: n * s / total for k, s in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    rest = n - sum(out.values())
    for k in sorted(sizes, key=lambda k: (-(exact[k] - out[k]), str(k)))[:rest]:
        out[k] += 1
    return out


def train_majorities(train_path: Path) -> dict:
    """Most common label per senator in train. Uses regexes, not json, to stay fast on 12 GB."""
    counts = defaultdict(Counter)
    with open(train_path) as f:
        for line in f:
            lab = _LABEL_RE.search(line)
            bio = _BIOGUIDE_RE.search(line)
            if lab and bio:
                counts[bio.group(1)][lab.group(1)] += 1
    return {b: c.most_common(1)[0][0] for b, c in counts.items()}


def choose(index: list[dict], n: int, break_share: float | None, seed: int):
    """index: [{line, senator, breaks}] for every row. Returns (chosen line numbers -> weight, info).

    break_share=None keeps the split's own (natural) share of party breaks."""
    groups = {True: defaultdict(list), False: defaultdict(list)}
    for r in index:
        groups[bool(r["breaks"])][r["senator"]].append(r["line"])
    n_pop = {g: sum(len(v) for v in groups[g].values()) for g in groups}
    if break_share is None:
        break_share = n_pop[True] / max(1, n_pop[True] + n_pop[False])
    n_break = min(round(n * break_share), n_pop[True])
    n_target = {True: n_break, False: min(n - n_break, n_pop[False])}
    rng = random.Random(seed)
    chosen, info = {}, {}
    for g in (True, False):
        alloc = allocate({s: len(v) for s, v in groups[g].items()}, n_target[g])
        picked = []
        for s in sorted(groups[g]):
            picked += rng.sample(groups[g][s], alloc[s])
        w = n_pop[g] / max(1, len(picked))
        for ln in picked:
            chosen[ln] = w
        info["breaks" if g else "no_breaks"] = {"population": n_pop[g], "sampled": len(picked),
                                                "weight": w}
    return chosen, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="make-dataset folder with test.jsonl")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--break-share", default="0.2",
                   help="share of party-break votes in the sample, or 'natural' for the "
                        "split's own share")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-weights", action="store_true",
                   help="don't write meta.sample_weight: metrics then describe the sample itself "
                        "(e.g. a balanced 50/50 break sample), not the full split")
    p.add_argument("--no-train-majority", action="store_true",
                   help="skip the pass over train.jsonl (senator-majority baseline)")
    args = p.parse_args()

    src = Path(args.src)
    split_path = src / f"{args.split}.jsonl"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seen = None
    ds_meta = {}
    if (src / "meta.json").exists():
        ds_meta = json.loads((src / "meta.json").read_text())
        per = ds_meta.get("per_senator") or {}
        seen = {b for b, c in per.items() if c.get("train", 0) > 0}

    majority = {}
    if not args.no_train_majority and (src / "train.jsonl").exists():
        t = time.time()
        print("reading train.jsonl for per-senator majority votes ...", flush=True)
        majority = train_majorities(src / "train.jsonl")
        print(f"  {len(majority)} senators ({time.time() - t:.0f}s)", flush=True)

    # Pass 1: index every row (and gather full-split reference stats).
    t = time.time()
    index, full_rows = [], []
    with open(split_path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            bio = m.get("bioguide_id")
            index.append({"line": i, "senator": bio, "breaks": bool(m.get("breaks_with_caucus"))})
            full_rows.append({"gold": str(r["label"]).strip(),
                              "meta": {"caucus_majority": m.get("caucus_majority"),
                                       "breaks_with_caucus": m.get("breaks_with_caucus"),
                                       "senator_train_majority": majority.get(bio)}})
    print(f"indexed {len(index)} rows ({time.time() - t:.0f}s)", flush=True)

    share = None if args.break_share == "natural" else float(args.break_share)
    chosen, info = choose(index, args.n, share, args.seed)

    # Pass 2: write the chosen rows with extra meta fields.
    n_out = 0
    with open(split_path) as f, open(out / f"{args.split}.jsonl", "w") as g:
        for i, line in enumerate(f):
            if i not in chosen:
                continue
            r = json.loads(line)
            m = r.setdefault("meta", {})
            bio = m.get("bioguide_id")
            if not args.no_weights:
                m["sample_weight"] = chosen[i]
            m["seen_in_train"] = (bio in seen) if seen is not None else None
            m["senator_train_majority"] = majority.get(bio)
            g.write(json.dumps(r) + "\n")
            n_out += 1

    st = split_path.stat()
    sample_meta = {
        "source": str(src), "split": args.split, "source_bytes": st.st_size,
        "source_code_commit": (ds_meta.get("code") or {}).get("commit"),
        "dataset_name": ds_meta.get("name"),
        "n_requested": args.n, "n_written": n_out, "seed": args.seed,
        "break_share": share if share is not None else "natural", "weighted": not args.no_weights, "groups": info,
        "senators_in_sample": len({r["senator"] for r in index if r["line"] in chosen}),
    }
    suffix = "" if args.split == "test" else f"_{args.split}"
    (out / f"sample_meta{suffix}.json").write_text(json.dumps(sample_meta, indent=2))
    ref = reference_baselines(full_rows)
    ref["n"] = len(full_rows)
    ref_name = ("full_test_reference.json" if args.split == "test"
                else f"full_{args.split}_reference.json")
    (out / ref_name).write_text(json.dumps(ref, indent=2))
    print(json.dumps({"sample": info, "full_reference": ref}, indent=2))


if __name__ == "__main__":
    main()
