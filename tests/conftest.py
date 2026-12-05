from __future__ import annotations

import json
from pathlib import Path

import pytest

from senate_train.profile import Profile
from senate_train.toy import write_toy


@pytest.fixture
def toy_dir(tmp_path: Path) -> Path:
    """A small make-dataset-format dataset (train 40 / val 12 / test 12)."""
    return write_toy(tmp_path / "toy_easy", n_train=40, n_val=12, n_test=12, seed=0)


@pytest.fixture
def local_profile(tmp_path: Path, monkeypatch) -> Profile:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    p = Profile(user="tester", machine="laptop", launcher="local", workdir=tmp_path / "work",
                path=tmp_path / "profile.yaml")
    p.path.write_text("user: tester\nmachine: laptop\nlauncher: local\n"
                      f"workdir: '{p.workdir}'\n", encoding="utf-8")
    monkeypatch.setenv("SENATE_TRAIN_PROFILE", str(p.path))
    return p


def write_rows(folder: Path, split: str, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def example(i: int, split: str, label: str = "Yea", date: str = "2020-01-01",
            senator: str = "A000001", cm: str | None = "Yea") -> dict:
    return {"id": f"v{i}:{senator}",
            "messages": [{"role": "system", "content": "S"},
                         {"role": "user", "content": f"vote {i}"},
                         {"role": "assistant", "content": label}],
            "label": label,
            "meta": {"split": split, "vote_date": date, "bioguide_id": senator,
                     "caucus_majority": cm}}
