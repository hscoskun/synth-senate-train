"""Made-up vote datasets for the smoke test (make-dataset format; no real data, no login).

toy_easy: the answer depends only on party (Democrat -> Yea, Republican -> Nay), so a working
pipeline reaches ~100% test accuracy in a few minutes with a small model.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

SENATORS = [("T000001", "Alex Avery", "D"), ("T000002", "Blair Brooks", "R"),
            ("T000003", "Casey Cole", "D"), ("T000004", "Drew Dunn", "R")]
TOPICS = ["tax cuts", "border security", "military spending", "oil drilling", "climate",
          "health care", "gun safety", "union rights"]
SYSTEM = ("You predict how a specific U.S. senator votes on a Senate roll-call vote, using only "
          "the information given. Answer with one word: Yea or Nay.")
STARTS = {"train": date(2015, 1, 5), "val": date(2023, 8, 1), "test": date(2024, 2, 1)}


def _row(split: str, i: int, rng: random.Random) -> dict:
    bioguide, name, party = rng.choice(SENATORS)
    topic = rng.choice(TOPICS)
    day = STARTS[split] + timedelta(days=i // 4)
    label = "Yea" if party == "D" else "Nay"
    party_name = {"D": "Democrat", "R": "Republican"}[party]
    user = (f"SENATOR\nName: {name}\nParty: {party_name}\n\nVOTE TO PREDICT\nDate: {day}\n"
            f"Question: On Passage of a bill about {topic}\n\n"
            f"How does {name} vote? Answer Yea or Nay.")
    vote_id = f"s{split[:2]}-{i:05d}"
    return {
        "id": f"{vote_id}:{bioguide}",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                     {"role": "assistant", "content": label}],
        "label": label,
        "meta": {"split": split, "vote_id": vote_id, "vote_date": day.isoformat(),
                 "bioguide_id": bioguide, "party": party, "caucus": party, "state": "XX",
                 "question": "On Passage of the Bill", "measure_type": "s",
                 "position": label, "caucus_majority": label, "breaks_with_caucus": False,
                 "party_line": True, "margin": 10, "topic": topic},
    }


def write_toy(dest: Path, n_train: int = 400, n_val: int = 100, n_test: int = 100,
              seed: int = 0) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        with open(dest / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(_row(split, i, rng)) + "\n")
    return dest
