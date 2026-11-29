"""Make small made-up vote datasets for testing the pipeline (no real data needed).

data/toy_easy: answer depends only on party (Democrat -> Yea, Republican -> Nay).
               A working pipeline reaches ~100% accuracy in a few minutes.
data/toy:      answer depends on party AND topic. Harder; a 0.5B model stays at chance
               with default settings, so use toy_easy for smoke tests.
"""

import json
import random
from pathlib import Path

LEAN = {"tax cuts": "R", "border security": "R", "military spending": "R", "oil drilling": "R",
        "climate": "D", "health care": "D", "gun safety": "D", "union rights": "D"}


def main():
    random.seed(0)
    for name in ("toy", "toy_easy"):
        Path(f"data/{name}").mkdir(parents=True, exist_ok=True)
    for split, n in [("train", 400), ("val", 100), ("test", 100)]:
        hard, easy = [], []
        for i in range(n):
            party = random.choice(["Democrat", "Republican"])
            topic = random.choice(list(LEAN))
            q = (f"You are a {party} senator. The Senate is voting on a bill about {topic}. "
                 "How do you vote?")
            yea_hard = (LEAN[topic] == "D") == (party == "Democrat")
            hard.append({"id": i, "question": q, "answer": "Yea" if yea_hard else "Nay"})
            easy.append({"id": i, "question": q, "answer": "Yea" if party == "Democrat" else "Nay"})
        for name, rows in (("toy", hard), ("toy_easy", easy)):
            with open(f"data/{name}/{split}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    print("wrote data/toy and data/toy_easy")


if __name__ == "__main__":
    main()
