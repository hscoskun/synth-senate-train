"""Exact log-probabilities of the answer choices, with as few forward passes as possible.

log p(choice | prompt) = sum over the choice's tokens. Only the logits at the answer positions
are computed (`logits_to_keep`), never the full sequence x vocabulary matrix.

Single-token choices are read from the distribution at the first answer position, which any
pass provides; each multi-token choice needs one pass over prompt + its tokens. Llama 3 in the
plain format: " Yea" = [" Y", "ea"], " Nay" = [" Nay"] -> ONE pass gives both.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from senate_train.data import answer_text, render_prompt


@dataclass
class ChoicePlan:
    choices: list[str]
    token_ids: list[list[int]]

    @property
    def multi(self) -> list[int]:
        return [i for i, t in enumerate(self.token_ids) if len(t) > 1]

    @property
    def passes(self) -> int:
        return max(1, len(self.multi))

    def describe(self, tokenizer) -> str:
        parts = []
        for c, ids in zip(self.choices, self.token_ids):
            pieces = [tokenizer.decode([i]) for i in ids]
            parts.append(f"{c} -> {pieces} ({len(ids)} token{'s' * (len(ids) > 1)})")
        return "; ".join(parts) + f"; {self.passes} forward pass(es) per example"


def make_plan(tokenizer, choices: list[str], prompt_format: str) -> ChoicePlan:
    ids = [tokenizer(answer_text(c, prompt_format), add_special_tokens=False)["input_ids"]
           for c in choices]
    for c, t in zip(choices, ids):
        if not t:
            raise ValueError(f"choice {c!r} encodes to no tokens")
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i != j and b[:len(a)] == a:
                raise ValueError(f"choice {choices[i]!r} is a prefix of {choices[j]!r} in this "
                                 "tokenizer, so their probabilities are not comparable")
    return ChoicePlan(list(choices), ids)


def encode_prompt(tokenizer, text: str) -> list[int]:
    """Token ids of the prompt, with exactly one BOS at the start (if the model has one)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    bos = tokenizer.bos_token_id
    if bos is not None and (not ids or ids[0] != bos):
        ids = [bos] + ids
    return ids


class Encoder:
    """messages -> prompt token ids, using the recipe's prompt format."""

    def __init__(self, tokenizer, prompt_format: str):
        self.tokenizer = tokenizer
        self.prompt_format = prompt_format

    def text(self, ex) -> str:
        return render_prompt(ex.messages, self.prompt_format, self.tokenizer,
                             ex.meta.get("vote_date"))

    def ids(self, ex) -> list[int]:
        return encode_prompt(self.tokenizer, self.text(ex))


def answer_logprobs(model, prompt_ids: list[int], cont: list[int]) -> torch.Tensor:
    """log-softmax rows predicting cont[0], cont[1], ... ([len(cont), vocab]); with cont empty,
    the single row predicting the first answer token."""
    dev = next(model.parameters()).device
    ids = torch.tensor([prompt_ids + cont], dtype=torch.long, device=dev)
    keep = len(cont) + 1
    logits = model(input_ids=ids, logits_to_keep=keep).logits[0]
    rows = logits[: max(len(cont), 1)]  # the last kept row predicts past the answer
    return F.log_softmax(rows.float(), dim=-1)


def gold_logprob(model, prompt_ids: list[int], plan: ChoicePlan, gold: int) -> torch.Tensor:
    """log p(gold | prompt) with gradients: one pass (prompt-only for a single-token answer)."""
    toks = plan.token_ids[gold]
    rows = answer_logprobs(model, prompt_ids, toks if len(toks) > 1 else [])
    return rows[torch.arange(len(toks), device=rows.device),
                torch.tensor(toks, device=rows.device)].sum()


@torch.no_grad()
def choice_logprobs(model, prompt_ids: list[int], plan: ChoicePlan) -> list[float]:
    """log p(choice | prompt) for every choice (no gradients)."""
    out: list[float | None] = [None] * len(plan.choices)
    root = None
    for m in plan.multi:
        toks = plan.token_ids[m]
        rows = answer_logprobs(model, prompt_ids, toks)
        root = rows[0] if root is None else root
        out[m] = float(sum(rows[j, t] for j, t in enumerate(toks)))
    if root is None:
        root = answer_logprobs(model, prompt_ids, [])[0]
    for i, toks in enumerate(plan.token_ids):
        if len(toks) == 1:
            out[i] = float(root[toks[0]])
    return out  # type: ignore[return-value]
