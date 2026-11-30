"""Shared tensor helpers (from HW3 posttrain/common.py)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_warned_truncation = False


def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer, max_prompt_tokens=None):
    """Tokenize prompt+output pairs.

    Returns input_ids, labels (input shifted by one) and response_mask, which is 1 on
    label positions that belong to the output. If max_prompt_tokens is set, long
    prompts are cut from the LEFT so the end of the prompt (the vote question) stays.
    """
    prompt_ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompt_strs]
    output_ids = [tokenizer(o, add_special_tokens=False)["input_ids"] for o in output_strs]
    bos = tokenizer.bos_token_id
    seqs, masks = [], []
    for p, o in zip(prompt_ids, output_ids):
        if max_prompt_tokens is not None and len(p) > max_prompt_tokens:
            global _warned_truncation
            if not _warned_truncation:
                print(f"WARNING: prompt of {len(p)} tokens cut to the last {max_prompt_tokens} "
                      "(raise --max-prompt-tokens to keep it whole)", flush=True)
                _warned_truncation = True
            p = p[-max_prompt_tokens:]
        # Chat templates already start with BOS; plain prompts get one added.
        if bos is not None and (not p or p[0] != bos):
            p = [bos] + p
        seqs.append(p + o)
        masks.append([0] * len(p) + [1] * len(o))
    max_len = max(len(s) for s in seqs)
    pad = tokenizer.pad_token_id
    input_ids = torch.full((len(seqs), max_len), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        input_ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(m)] = torch.tensor(m, dtype=torch.bool)
    return {
        "input_ids": input_ids[:, :-1],
        "labels": input_ids[:, 1:],
        "response_mask": mask[:, 1:],
        "attention_mask": (torch.arange(max_len)[None, :] < torch.tensor([len(s) for s in seqs])[:, None])[:, :-1],
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def get_response_log_probs(model, input_ids, labels, attention_mask=None, return_token_entropy=False):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logp = F.log_softmax(logits.float(), dim=-1)
    out = {"log_probs": logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)}
    if return_token_entropy:
        out["token_entropy"] = compute_entropy(logits)
    return out


def masked_mean(tensor, mask, dim=None):
    mask = mask.to(tensor.dtype)
    if dim is None:
        return (tensor * mask).sum() / mask.sum()
    return (tensor * mask).sum(dim=dim) / mask.sum(dim=dim)


def masked_normalize(tensor, mask, normalize_constant=1.0, dim=None):
    mask = mask.to(tensor.dtype)
    total = (tensor * mask).sum() if dim is None else (tensor * mask).sum(dim=dim)
    return total / normalize_constant
