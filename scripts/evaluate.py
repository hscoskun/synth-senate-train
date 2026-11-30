"""Evaluate a model (zero-shot base model, or base + trained LoRA adapter) on a split.

Writes predictions.jsonl (one row per vote) and metrics.json.

Examples:
    # Baseline / prompting (no training):
    uv run python scripts/evaluate.py --data hf:<path> --chat-template --out results/P1-K000383
    # After fine-tuning:
    uv run python scripts/evaluate.py --data hf:<path> --chat-template \
        --adapter results/S1-K000383/final --out results/S1-K000383/eval
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from _common_args import add_data_args  # noqa: E402

from senate_train.data import format_answer, format_prompt, label_counts, load_split  # noqa: E402
from senate_train.scoring import score_choices  # noqa: E402
from senate_train.utils import (env_info, load_model_and_tokenizer, write_json,  # noqa: E402
                                write_jsonl)


def metrics(preds, choices, train_majority=None):
    n = len(preds)
    out = {"n": n, "accuracy": sum(p["correct"] for p in preds) / max(1, n),
           "gold_labels": label_counts([{"answer": p["gold"]} for p in preds]),
           "pred_labels": label_counts([{"answer": p["pred"]} for p in preds]),
           "per_label_accuracy": {}}
    for c in choices:
        rows = [p for p in preds if p["gold"] == c]
        if rows:
            out["per_label_accuracy"][c] = sum(p["correct"] for p in rows) / len(rows)
    out["macro_accuracy"] = (sum(out["per_label_accuracy"].values())
                             / max(1, len(out["per_label_accuracy"])))
    for c in choices:  # "always say X" baselines
        out[f"always_{c}_accuracy"] = sum(p["gold"] == c for p in preds) / max(1, n)
    if train_majority:
        out["train_majority_label"] = train_majority
    return out


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--adapter", default=None, help="folder with a trained LoRA adapter")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="for quick debugging")
    args = p.parse_args()

    choices = [c.strip() for c in args.choices.split(",")]
    rows = load_split(args.data, args.split, args.prompt_field, args.answer_field)
    if args.limit:
        rows = rows[: args.limit]
    if isinstance(rows[0]["prompt"], list):  # chat-turn prompts always use the chat template
        args.chat_template = True
    try:
        train_counts = label_counts(load_split(args.data, "train", args.prompt_field,
                                               args.answer_field))
        majority = next(iter(train_counts))
    except FileNotFoundError:
        majority = None
    unknown = {r["answer"] for r in rows} - set(choices)
    if unknown:
        print(f"WARNING: gold answers not in --choices: {unknown}")

    model, tok = load_model_and_tokenizer(args.model, adapter=args.adapter,
                                          dtype=torch.bfloat16)
    prompts = [format_prompt(r["prompt"], tok, args.chat_template, args.system) for r in rows]
    scores = score_choices(model, tok, prompts, [format_answer(c, args.chat_template)
                                                 for c in choices],
                           args.batch_size, args.max_prompt_tokens)
    preds = []
    for r, sc in zip(rows, scores):
        pred = choices[max(range(len(choices)), key=sc.__getitem__)]
        preds.append({"id": r["id"], "gold": r["answer"], "pred": pred,
                      "scores": dict(zip(choices, sc)), "correct": pred == r["answer"],
                      "meta": r["meta"]})

    out = Path(args.out)
    write_jsonl(out / "predictions.jsonl", preds)
    m = metrics(preds, choices, majority)
    write_json(out / "metrics.json", {**m, "args": vars(args), "env": env_info()})
    print({k: v for k, v in m.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
