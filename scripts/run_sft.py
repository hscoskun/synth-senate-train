"""Supervised fine-tuning on make-dataset splits (adapted from HW3 scripts/run_sft.py).

Example (LoRA on an 8B instruct model):
    uv run python scripts/run_sft.py --data hf:<path> --model meta-llama/Llama-3.1-8B-Instruct \
        --lora --chat-template --out results/S1-K000383
"""

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from _common_args import add_data_args  # noqa: E402

from senate_train.common import get_response_log_probs, tokenize_prompt_and_output  # noqa: E402
from senate_train.data import format_answer, format_prompt, label_counts, load_split  # noqa: E402
from senate_train.scoring import score_choices  # noqa: E402
from senate_train.sft import sft_microbatch_train_step  # noqa: E402
from senate_train.utils import (JsonlLogger, autocast, device, env_info,  # noqa: E402
                                load_model_and_tokenizer, save_model, set_seed, warmup_cosine,
                                write_json)


def parse():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--out", required=True)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=None, help="default: 2e-4 with LoRA, 2e-5 without")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--max-val", type=int, default=200, help="val examples used during training")
    p.add_argument("--max-train", type=int, default=None, help="for quick debugging")
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_examples(rows, tok, args):
    return [(format_prompt(r["prompt"], tok, args.chat_template, args.system),
             format_answer(r["answer"], args.chat_template) + tok.eos_token, r["answer"])
            for r in rows]


@torch.no_grad()
def evaluate(model, tok, examples, args, choices):
    model.eval()
    loss_sum, n_tok = 0.0, 0
    for s in range(0, len(examples), args.micro_batch_size):
        ch = examples[s : s + args.micro_batch_size]
        b = tokenize_prompt_and_output([e[0] for e in ch], [e[1] for e in ch], tok,
                                       args.max_prompt_tokens)
        b = {k: v.to(device()) for k, v in b.items()}
        with autocast():
            lp = get_response_log_probs(model, b["input_ids"], b["labels"],
                                        b["attention_mask"])["log_probs"]
        loss_sum += -(lp * b["response_mask"]).sum().item()
        n_tok += int(b["response_mask"].sum().item())
    scores = score_choices(model, tok, [e[0] for e in examples],
                           [format_answer(c, args.chat_template) for c in choices],
                           args.micro_batch_size, args.max_prompt_tokens)
    acc = sum(choices[max(range(len(choices)), key=sc.__getitem__)] == e[2]
              for sc, e in zip(scores, examples)) / max(1, len(examples))
    model.train()
    return {"val_loss": loss_sum / max(1, n_tok), "val_acc": acc}


def main():
    args = parse()
    set_seed(args.seed)
    lr = args.lr or (2e-4 if args.lora else 2e-5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", {**vars(args), "lr": lr, "env": env_info()})

    choices = [c.strip() for c in args.choices.split(",")]
    train_rows = load_split(args.data, "train", args.prompt_field, args.answer_field)
    val_rows = load_split(args.data, "val", args.prompt_field, args.answer_field)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    if isinstance(train_rows[0]["prompt"], list):  # chat-turn prompts always use the chat template
        args.chat_template = True
    print("train labels:", label_counts(train_rows), "| val labels:", label_counts(val_rows))

    model, tok = load_model_and_tokenizer(args.model, lora=args.lora, lora_r=args.lora_r,
                                          lora_alpha=args.lora_alpha,
                                          gradient_checkpointing=not args.no_grad_checkpointing)
    train = make_examples(train_rows, tok, args)
    val = make_examples(val_rows, tok, args)[: args.max_val]

    avg_resp = sum(len(tok(e[1], add_special_tokens=False)["input_ids"]) for e in train) / len(train)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    accum = max(1, args.batch_size // args.micro_batch_size)
    steps_per_epoch = max(1, len(train) // args.batch_size)
    total = steps_per_epoch * args.epochs
    log = JsonlLogger(out / "train_log.jsonl")
    log.log(step=0, **evaluate(model, tok, val, args, choices))

    step = 0
    best = None  # ((val_acc, -val_loss), step) of the best training eval so far
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(train)
        for b0 in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            batch = train[b0 : b0 + args.batch_size]
            for g in opt.param_groups:
                g["lr"] = lr * warmup_cosine(step, total, args.warmup)
            loss_total = 0.0
            for m0 in range(0, len(batch), args.micro_batch_size):
                mb = batch[m0 : m0 + args.micro_batch_size]
                b = tokenize_prompt_and_output([e[0] for e in mb], [e[1] for e in mb], tok,
                                               args.max_prompt_tokens)
                b = {k: v.to(device()) for k, v in b.items()}
                with autocast():
                    lp = get_response_log_probs(model, b["input_ids"], b["labels"],
                                                b["attention_mask"])["log_probs"]
                loss, _ = sft_microbatch_train_step(lp, b["response_mask"], accum, avg_resp)
                loss_total += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": epoch, "loss": loss_total, "grad_norm": gnorm,
                   "lr": opt.param_groups[0]["lr"]}
            if step % args.eval_every == 0 or step == total:
                rec.update(evaluate(model, tok, val, args, choices))
                key = (rec["val_acc"], -rec["val_loss"])
                if best is None or key > best[0]:
                    best = (key, step)
                    save_model(model, tok, out / "best")
                    write_json(out / "best" / "best.json", {"step": step, "epoch": epoch,
                               "val_acc": rec["val_acc"], "val_loss": rec["val_loss"]})
                    rec["saved_best"] = True
                    print(f"step {step}: new best val_acc={rec['val_acc']:.4f} "
                          f"val_loss={rec['val_loss']:.4f}, saved to {out / 'best'}")
            log.log(**rec)

    save_model(model, tok, out / "final")
    print("saved to", out / "final")
    if best is not None:
        (acc, neg_loss), best_step = best
        print(f"best: step {best_step} (val_acc={acc:.4f}, val_loss={-neg_loss:.4f}) in {out / 'best'}")
        log.log(best_step=best_step, best_val_acc=acc, best_val_loss=-neg_loss)


if __name__ == "__main__":
    main()
