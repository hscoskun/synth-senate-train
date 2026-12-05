"""Evaluate with vLLM: log-prob scoring, direct generation, or chain-of-thought ("thinking").

Modes:
  logprob  No generation. Compares log P(choice | prompt) for each choice, the same rule as
           scripts/evaluate.py (senate_train.scoring.score_choices), but much faster.
  direct   Greedy generation with the dataset prompt as-is ("Answer Yea or Nay."), then parse.
  cot      Greedy generation after asking the model to reason step by step and finish with
           "Final answer: Yea|Nay", then parse. Llama-3.1-Instruct has no built-in thinking
           mode, so this is how the "with thinking" baseline is defined.

Writes predictions.jsonl (same fields as evaluate.py, plus raw_output / n_gen_tokens /
finish_reason for generation modes) and metrics.json.

Examples:
    uv run --extra vllm python scripts/generate_eval.py --data data/G1-test-sample-2k \
        --mode cot --out results/baselines/B-cot
    # after fine-tuning:
    uv run --extra vllm python scripts/generate_eval.py --data data/G1-test-sample-2k \
        --mode logprob --adapter results/G1/final --out results/G1/eval-logprob
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common_args import add_data_args  # noqa: E402

from senate_train.data import format_answer, format_prompt, load_split  # noqa: E402
from senate_train.metrics import metrics  # noqa: E402
from senate_train.parsing import parse_vote  # noqa: E402

SYSTEM_ONE_WORD = "Answer with one word: Yea or Nay."
SYSTEM_COT = ("First reason step by step about the senator's party and caucus, state, record, "
              "speeches, and earlier votes, and about what the measure does and how the vote "
              "is framed. Then end with a final line of exactly \"Final answer: Yea\" or "
              "\"Final answer: Nay\".")
USER_ONE_WORD = "Answer Yea or Nay."
USER_COT = ("Think it through step by step, then give your answer on the last line as "
            "\"Final answer: Yea\" or \"Final answer: Nay\".")


def to_cot(msgs):
    """Rewrite make-dataset chat turns so the model reasons before answering."""
    out = []
    for m in msgs:
        m = dict(m)
        if m["role"] == "system":
            c = m["content"]
            m["content"] = (c.replace(SYSTEM_ONE_WORD, SYSTEM_COT) if SYSTEM_ONE_WORD in c
                            else f"{c.rstrip()} {SYSTEM_COT}")
        out.append(m)
    for m in reversed(out):
        if m["role"] == "user":
            c = m["content"].rstrip()
            m["content"] = (c[: -len(USER_ONE_WORD)] + USER_COT if c.endswith(USER_ONE_WORD)
                            else f"{c}\n\n{USER_COT}")
            break
    if not any(m["role"] == "system" for m in out):
        out.insert(0, {"role": "system", "content": SYSTEM_COT})
    return out


def prompt_token_ids(text, tok, max_prompt_tokens):
    """Same tokenization and left-truncation as senate_train.common.tokenize_prompt_and_output."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    cut = max_prompt_tokens is not None and len(ids) > max_prompt_tokens
    if cut:
        ids = ids[-max_prompt_tokens:]
    bos = tok.bos_token_id
    if bos is not None and (not ids or ids[0] != bos):
        ids = [bos] + ids
    return ids, cut


def logprob_scores(llm, prompts_ids, choice_ids, lora):
    """Return per-prompt [log P(choice)] lists, plus how many rows needed the exact fallback."""
    from vllm import SamplingParams

    n_c = len(choice_ids)
    scores = [[None] * n_c for _ in prompts_ids]
    single = all(len(c) == 1 for c in choice_ids)
    need_exact = list(range(len(prompts_ids)))
    if single:
        # One pass: next-token top-20 log-probs. A choice outside the top 20 is certainly less
        # likely than any choice inside it, so the decision is exact if at least one is present.
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts_ids], sp,
                            lora_request=lora)
        need_exact = []
        for i, o in enumerate(outs):
            top = o.outputs[0].logprobs[0]  # {token_id: Logprob}
            floor = min(lp.logprob for lp in top.values())
            found = False
            for c, ids in enumerate(choice_ids):
                if ids[0] in top:
                    scores[i][c] = top[ids[0]].logprob
                    found = True
                else:
                    scores[i][c] = floor - 1e-3  # below the top 20; exact value unknown
            if not found:
                need_exact.append(i)
    if need_exact:
        # Exact: score prompt+choice with prompt_logprobs (handles multi-token choices).
        sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
        reqs, keys = [], []
        for i in need_exact:
            for c, ids in enumerate(choice_ids):
                reqs.append({"prompt_token_ids": prompts_ids[i] + ids})
                keys.append((i, c, len(ids)))
        outs = llm.generate(reqs, sp, lora_request=lora)
        for (i, c, k), o, r in zip(keys, outs, reqs):
            pl = o.prompt_logprobs  # one entry per prompt token (first is None)
            ids = r["prompt_token_ids"]
            scores[i][c] = sum(pl[j][ids[j]].logprob for j in range(len(ids) - k, len(ids)))
    return scores, len(need_exact)


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--mode", choices=["logprob", "direct", "cot"], required=True)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--adapter", default=None, help="folder with a trained LoRA adapter")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="default: 8 for direct, 1024 for cot")
    p.add_argument("--offset", type=int, default=0, help="skip the first N rows (for splitting)")
    p.add_argument("--limit", type=int, default=None, help="for quick debugging")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = {"logprob": 1, "direct": 8, "cot": 1024}[args.mode]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    choices = [c.strip() for c in args.choices.split(",")]
    rows = load_split(args.data, args.split, args.prompt_field, args.answer_field)
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[: args.limit]
    if not isinstance(rows[0]["prompt"], list):
        args.chat_template = args.chat_template or args.mode != "logprob"

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts_ids, n_cut = [], 0
    for r in rows:
        msgs = r["prompt"]
        if args.mode == "cot":
            if not isinstance(msgs, list):
                msgs = [{"role": "user", "content": msgs}]
            msgs = to_cot(msgs)
        text = format_prompt(msgs, tok, args.chat_template, args.system)
        ids, cut = prompt_token_ids(text, tok, args.max_prompt_tokens)
        prompts_ids.append(ids)
        n_cut += cut
    lens = sorted(len(x) for x in prompts_ids)
    print(f"{len(rows)} prompts; tokens median {lens[len(lens) // 2]}, max {lens[-1]}; "
          f"{n_cut} cut to --max-prompt-tokens {args.max_prompt_tokens}", flush=True)
    if n_cut:
        print(f"WARNING: {n_cut} prompts were left-truncated", flush=True)

    choice_ids = [tok(format_answer(c, args.chat_template), add_special_tokens=False)["input_ids"]
                  for c in choices]
    print("choice tokens:", {c: ids for c, ids in zip(choices, choice_ids)}, flush=True)

    lora, llm_kw = None, {}
    if args.adapter:
        from vllm.lora.request import LoRARequest
        cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
        llm_kw = {"enable_lora": True, "max_lora_rank": max(16, int(cfg.get("r", 16)))}
        lora = LoRARequest("adapter", 1, str(Path(args.adapter).resolve()))
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed,
              max_model_len=lens[-1] + max(len(c) for c in choice_ids) + args.max_new_tokens + 8,
              enable_prefix_caching=True, gpu_memory_utilization=args.gpu_memory_utilization,
              **llm_kw)

    t0 = time.time()
    preds = []
    if args.mode == "logprob":
        scores, n_exact = logprob_scores(llm, prompts_ids, choice_ids, lora)
        for r, sc in zip(rows, scores):
            pred = choices[max(range(len(choices)), key=sc.__getitem__)]
            preds.append({"id": r["id"], "gold": r["answer"], "pred": pred,
                          "scores": dict(zip(choices, sc)), "correct": pred == r["answer"],
                          "meta": r["meta"]})
        extra = {"rows_scored_exactly": n_exact}
    else:
        sp = SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0)
        outs = llm.generate([{"prompt_token_ids": x} for x in prompts_ids], sp, lora_request=lora)
        for r, o in zip(rows, outs):
            g = o.outputs[0]
            pred = parse_vote(g.text, choices)
            preds.append({"id": r["id"], "gold": r["answer"], "pred": pred,
                          "correct": pred == r["answer"], "parsed": pred is not None,
                          "raw_output": g.text, "n_gen_tokens": len(g.token_ids),
                          "finish_reason": g.finish_reason, "meta": r["meta"]})
        n_gen = [p["n_gen_tokens"] for p in preds]
        extra = {"mean_gen_tokens": sum(n_gen) / len(n_gen),
                 "hit_max_new_tokens": sum(p["finish_reason"] == "length" for p in preds)}
    elapsed = time.time() - t0

    from senate_train.utils import env_info, write_json, write_jsonl

    out = Path(args.out)
    write_jsonl(out / "predictions.jsonl", preds)
    m = metrics(preds, choices, ci=True)
    m.update(extra)
    m["n_prompts_truncated"] = n_cut
    m["prompt_tokens"] = {"median": lens[len(lens) // 2], "max": lens[-1],
                          "mean": sum(lens) / len(lens)}
    m["seconds"] = elapsed
    write_json(out / "metrics.json", {**m, "args": vars(args), "env": env_info()})
    print({k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v)
           for k, v in m.items() if not isinstance(v, (dict, list))})


if __name__ == "__main__":
    main()
