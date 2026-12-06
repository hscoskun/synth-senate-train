import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_eval_sample import allocate, choose  # noqa: E402


def test_allocate_sums_and_caps():
    a = allocate({"A": 50, "B": 30, "C": 20}, 10)
    assert a == {"A": 5, "B": 3, "C": 2}
    assert sum(allocate({"A": 1, "B": 1, "C": 1}, 2).values()) == 2
    assert allocate({"A": 2}, 10) == {"A": 2}


def test_choose_weights_recover_population():
    index = [{"line": i, "senator": f"S{i % 4}", "breaks": i % 10 == 0} for i in range(1000)]
    chosen, info = choose(index, 100, 0.2, seed=0)
    assert len(chosen) == 100 and info["breaks"]["sampled"] == 20
    assert abs(sum(chosen.values()) - 1000) < 1e-6
    assert chosen == choose(index, 100, 0.2, seed=0)[0]  # reproducible


def test_end_to_end(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with open(src / "test.jsonl", "w") as f:
        for i in range(200):
            brk = i % 10 == 0
            f.write(json.dumps({"id": i, "messages": [], "label": "Nay" if brk else "Yea",
                                "meta": {"bioguide_id": f"S{i % 3}", "breaks_with_caucus": brk,
                                         "caucus_majority": "Yea"}}) + "\n")
    (src / "meta.json").write_text(json.dumps({"per_senator": {"S0": {"train": 5},
                                                               "S1": {"train": 0}}}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_eval_sample.py"), "--src", str(src),
                    "--n", "50", "--out", str(out)], check=True, capture_output=True)
    with open(out / "test.jsonl") as f:
        rows = [json.loads(x) for x in f]
    assert len(rows) == 50
    assert sum(r["meta"]["breaks_with_caucus"] for r in rows) == 10
    assert abs(sum(r["meta"]["sample_weight"] for r in rows) - 200) < 1e-6
    assert {r["meta"]["seen_in_train"] for r in rows if r["meta"]["bioguide_id"] == "S0"} == {True}
    ref = json.loads((out / "full_test_reference.json").read_text())
    assert ref["n"] == 200 and abs(ref["always_Yea"] - 0.9) < 1e-9 and ref["party_line"] == 0.9


def test_no_weights_balanced(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with open(src / "test.jsonl", "w") as f:
        for i in range(200):
            f.write(json.dumps({"id": i, "messages": [], "label": "Yea",
                                "meta": {"bioguide_id": "S", "breaks_with_caucus": i % 4 == 0}})
                    + "\n")
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_eval_sample.py"), "--src", str(src),
                    "--n", "40", "--break-share", "0.5", "--no-weights", "--out", str(out)],
                   check=True, capture_output=True)
    with open(out / "test.jsonl") as f:
        rows = [json.loads(x) for x in f]
    assert sum(r["meta"]["breaks_with_caucus"] for r in rows) == 20
    assert all("sample_weight" not in r["meta"] for r in rows)


def test_split_names_files(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for split in ("train", "test"):
        with open(src / f"{split}.jsonl", "w") as f:
            for i in range(40):
                f.write(json.dumps({"id": f"{split}-{i}", "messages": [], "label": "Yea",
                                    "meta": {"bioguide_id": "S",
                                             "breaks_with_caucus": i % 4 == 0}}) + "\n")
    out = tmp_path / "out"
    for split in ("train", "test"):
        subprocess.run([sys.executable, str(ROOT / "scripts/make_eval_sample.py"), "--src",
                        str(src), "--split", split, "--n", "10", "--break-share", "0.5",
                        "--no-weights", "--no-train-majority", "--out", str(out)],
                       check=True, capture_output=True)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["full_test_reference.json", "full_train_reference.json",
                     "sample_meta.json", "sample_meta_train.json", "test.jsonl", "train.jsonl"]
    with open(out / "train.jsonl") as f:
        rows = [json.loads(x) for x in f]
    assert len(rows) == 10 and all(r["id"].startswith("train-") for r in rows)


def test_choose_natural_share():
    index = [{"line": i, "senator": f"S{i % 4}", "breaks": i % 10 == 0} for i in range(1000)]
    chosen, info = choose(index, 200, None, seed=0)
    assert len(chosen) == 200 and info["breaks"]["sampled"] == 20  # 10% like the population
    assert info["breaks"]["weight"] == info["no_breaks"]["weight"]  # a plain random sample
