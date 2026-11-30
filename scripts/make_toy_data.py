"""Make small made-up vote datasets for testing the pipeline (no real data needed).

Rows use the make-dataset format: {"id", "messages", "label", "meta"}.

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
SYSTEM = ("You predict how a specific U.S. senator votes on Senate roll-call votes. "
          "Answer with one word: Yea or Nay.")


def row(i, party, topic, label):
    user = (f"SENATOR\nParty: {party}.\n\nVOTE TO PREDICT\nA bill about {topic}.\n\n"
            "How does the senator vote?")
    return {"id": f"toy-{i}",
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": label}],
            "label": label,
            "meta": {"party": party[0], "topic": topic}}


def main():
    random.seed(0)
    for name in ("toy", "toy_easy"):
        Path(f"data/{name}").mkdir(parents=True, exist_ok=True)
    for split, n in [("train", 400), ("val", 100), ("test", 100)]:
        hard, easy = [], []
        for i in range(n):
            party = random.choice(["Democrat", "Republican"])
            topic = random.choice(list(LEAN))
            yea_hard = (LEAN[topic] == "D") == (party == "Democrat")
            hard.append(row(i, party, topic, "Yea" if yea_hard else "Nay"))
            easy.append(row(i, party, topic, "Yea" if party == "Democrat" else "Nay"))
        for name, rows in (("toy", hard), ("toy_easy", easy)):
            with open(f"data/{name}/{split}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    print("wrote data/toy and data/toy_easy")


if __name__ == "__main__":
    main()
