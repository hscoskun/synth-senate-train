"""Predict by comparing the model's log-probability of each answer choice (e.g. Yea vs Nay).

This avoids free-text generation: the model 'votes' for whichever choice it finds more likely.
"""

from __future__ import annotations

import torch

from .common import get_response_log_probs, tokenize_prompt_and_output
from .utils import autocast, device


@torch.no_grad()
def score_choices(model, tok, prompts, choices, batch_size=8, max_prompt_tokens=None):
    """prompts: formatted prompt strings. choices: formatted answer strings.

    Returns a list (one per prompt) of summed log-probs, one per choice.
    """
    model.eval()
    pairs = [(i, c) for i in range(len(prompts)) for c in range(len(choices))]
    scores = [[0.0] * len(choices) for _ in prompts]
    for s in range(0, len(pairs), batch_size):
        chunk = pairs[s : s + batch_size]
        batch = tokenize_prompt_and_output([prompts[i] for i, _ in chunk],
                                           [choices[c] for _, c in chunk], tok, max_prompt_tokens)
        batch = {k: v.to(device()) for k, v in batch.items()}
        with autocast():
            lp = get_response_log_probs(model, batch["input_ids"], batch["labels"],
                                        batch["attention_mask"])["log_probs"]
        summed = (lp * batch["response_mask"]).sum(-1).tolist()
        for (i, c), v in zip(chunk, summed):
            scores[i][c] = v
    return scores
