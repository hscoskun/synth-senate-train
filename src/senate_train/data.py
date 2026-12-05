"""Read make-dataset folders (train/val/test .jsonl). No torch here, so this runs anywhere.

Each line is {"id", "messages": [system, user, assistant], "label": "Yea"|"Nay", "meta"}.
The final assistant turn holds the answer and is never shown to the model.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterator

SPLITS = ("train", "val", "test")


class DataError(Exception):
    pass


@dataclass
class Example:
    id: str
    messages: list[dict]  # chat turns without the final answer turn
    label: str
    meta: dict
    split: str

    @property
    def senator(self) -> str | None:
        return self.meta.get("bioguide_id")


def split_file(folder: Path, split: str) -> Path | None:
    folder = Path(folder)
    for name in (f"{split}.jsonl", f"{split}.json"):
        if (folder / name).exists():
            return folder / name
    return None


def available_splits(folder: Path) -> list[str]:
    return [s for s in SPLITS if split_file(folder, s)]


def strip_answer(messages: list[dict]) -> list[dict]:
    """Drop the trailing assistant turn (it holds the answer)."""
    msgs = list(messages)
    if msgs and msgs[-1].get("role") == "assistant":
        msgs = msgs[:-1]
    return msgs


def iter_split(folder: Path, split: str) -> Iterator[Example]:
    path = split_file(folder, split)
    if path is None:
        raise DataError(f"no {split}.jsonl in {folder}")
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in ("id", "messages", "label") if k not in row]
            if missing:
                raise DataError(f"{path.name}:{lineno}: missing {missing}")
            yield Example(id=str(row["id"]), messages=strip_answer(row["messages"]),
                          label=str(row["label"]).strip(), meta=row.get("meta") or {},
                          split=split)


def _rng(seed: int, *parts) -> random.Random:
    return random.Random(f"{seed}|" + "|".join(map(str, parts)))


def stratified_sample(examples: list[Example], n: int, seed: int = 0) -> list[Example]:
    """n examples spread over senators in proportion to their counts; keeps file order."""
    if n >= len(examples):
        return list(examples)
    groups: dict[str | None, list[int]] = defaultdict(list)
    for i, e in enumerate(examples):
        groups[e.senator].append(i)
    total = len(examples)
    quota = {k: n * len(v) // total for k, v in groups.items()}
    # hand out the remainder to the groups with the largest fractional parts
    rest = n - sum(quota.values())
    order = sorted(groups, key=lambda k: (-(n * len(groups[k]) / total - quota[k]), str(k)))
    for k in order[:rest]:
        quota[k] += 1
    keep: list[int] = []
    for k, idx in groups.items():
        keep += _rng(seed, "sample", k).sample(idx, quota[k])
    return [examples[i] for i in sorted(keep)]


def load_split(folder: Path, split: str, *, senators=None, max_per_senator: int | None = None,
               max_examples: int | None = None, seed: int = 0) -> list[Example]:
    wanted = set(senators) if senators else None
    rows = [e for e in iter_split(folder, split) if wanted is None or e.senator in wanted]
    if wanted:
        found = {e.senator for e in rows}
        if wanted - found:
            raise DataError(f"no {split} examples for senators {sorted(wanted - found)}")
    if max_per_senator:
        by: dict[str | None, list[int]] = defaultdict(list)
        for i, e in enumerate(rows):
            by[e.senator].append(i)
        keep = sorted(i for k, idx in by.items()
                      for i in (_rng(seed, "cap", k).sample(idx, max_per_senator)
                                if len(idx) > max_per_senator else idx))
        rows = [rows[i] for i in keep]
    if max_examples and len(rows) > max_examples:
        rows = stratified_sample(rows, max_examples, seed)
    return rows


def label_counts(examples) -> dict[str, int]:
    return dict(Counter(e.label for e in examples).most_common())


# ---- turning messages into model input ----------------------------------------------------

def _date_string(iso: str) -> str:
    return date.fromisoformat(iso[:10]).strftime("%d %b %Y")


def render_prompt(messages: list[dict], prompt_format: str = "plain", tokenizer=None,
                  vote_date: str | None = None) -> str:
    """Prompt text that ends right where the answer starts.

    plain: the turns' text separated by blank lines, then "\\nAnswer:" (base models; no special
    tokens). chat_template: the tokenizer's own chat template (Instruct models); the vote date
    is passed as `date_string`, so Llama 3.1's template does not claim "Today Date: 26 Jul 2024".
    """
    if prompt_format == "plain":
        return "\n\n".join(str(m["content"]).strip() for m in messages) + "\nAnswer:"
    if prompt_format == "chat_template":
        if tokenizer is None or not getattr(tokenizer, "chat_template", None):
            raise DataError("this tokenizer has no chat template; use prompt_format: plain")
        extra = {"date_string": _date_string(vote_date)} if vote_date else {}
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False, **extra)
    raise DataError(f"unknown prompt_format {prompt_format!r}")


def answer_text(choice: str, prompt_format: str = "plain") -> str:
    """The answer as it follows the prompt: ' Yea' after 'Answer:', 'Yea' after a chat header."""
    return f" {choice}" if prompt_format == "plain" else choice


def prompt_sha1(messages: list[dict]) -> str:
    blob = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


# ---- integrity checks ---------------------------------------------------------------------

def check_dataset(folder: Path, choices=("Yea", "Nay"), max_problems: int = 10) -> dict:
    """One pass over every split. Raises DataError listing the problems; returns a summary.

    Checks: each line is a complete example whose last turn is the answer and equals the label;
    labels are valid; ids are unique and never shared between splits; meta.split matches the
    file; vote dates are in order (train < val < test), so no future vote reaches training.
    """
    folder = Path(folder)
    splits = available_splits(folder)
    if not splits:
        raise DataError(f"no train/val/test .jsonl files in {folder}")
    problems: list[str] = []
    report: dict = {"splits": {}}
    ids_by_split: dict[str, set[str]] = {}

    def problem(msg: str) -> None:
        problems.append(msg)

    for split in splits:
        path = split_file(folder, split)
        ids: set[str] = set()
        labels: Counter = Counter()
        senators: set = set()
        first = last = None
        n = 0
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if len(problems) > max_problems:
                    break
                if not line.strip():
                    continue
                where = f"{path.name}:{lineno}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    problem(f"{where}: not valid JSON ({e.msg})")
                    continue
                missing = [k for k in ("id", "messages", "label") if k not in row]
                if missing:
                    problem(f"{where}: missing {missing}")
                    continue
                msgs, label = row["messages"], str(row["label"]).strip()
                if not isinstance(msgs, list) or len(msgs) < 2:
                    problem(f"{where}: `messages` must hold the prompt and the answer turn")
                    continue
                if msgs[-1].get("role") != "assistant":
                    problem(f"{where}: the last turn is not the answer (assistant) turn")
                elif str(msgs[-1].get("content", "")).strip() != label:
                    problem(f"{where}: answer turn {msgs[-1].get('content')!r} != label {label!r}")
                if any(m.get("role") == "assistant" for m in msgs[:-1]):
                    problem(f"{where}: an assistant turn inside the prompt")
                if label not in choices:
                    problem(f"{where}: label {label!r} is not one of {list(choices)}")
                rid = str(row["id"])
                if rid in ids:
                    problem(f"{where}: duplicate id {rid}")
                ids.add(rid)
                meta = row.get("meta") or {}
                if meta.get("split") not in (None, split):
                    problem(f"{where}: meta.split is {meta.get('split')!r} in {split}.jsonl")
                d = meta.get("vote_date")
                if d:
                    first = d if first is None or d < first else first
                    last = d if last is None or d > last else last
                labels[label] += 1
                senators.add(meta.get("bioguide_id"))
                n += 1
        report["splits"][split] = {"n": n, "labels": dict(labels),
                                   "senators": len(senators - {None}),
                                   "first_date": first, "last_date": last}
        ids_by_split[split] = ids
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            shared = ids_by_split[a] & ids_by_split[b]
            if shared:
                problem(f"{len(shared)} ids are in both {a} and {b} (e.g. {sorted(shared)[0]})")
    dated = [s for s in splits if report["splits"][s]["last_date"]]
    for a, b in zip(dated, dated[1:]):
        if report["splits"][a]["last_date"] >= report["splits"][b]["first_date"]:
            problem(f"dates overlap: {a} ends {report['splits'][a]['last_date']}, "
                    f"{b} starts {report['splits'][b]['first_date']}")
    if problems:
        more = f"\n(and more; first {max_problems} shown)" if len(problems) > max_problems else ""
        raise DataError(f"dataset {folder.name} failed checks:\n  " +
                        "\n  ".join(problems[:max_problems]) + more)
    return report
