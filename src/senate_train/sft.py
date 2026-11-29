"""SFT micro-batch step (from HW3 posttrain/sft.py)."""

from .common import masked_normalize


def sft_microbatch_train_step(policy_log_probs, response_mask, gradient_accumulation_steps,
                              normalize_constant=1.0):
    per_example = masked_normalize(policy_log_probs, response_mask, normalize_constant, dim=-1)
    loss = -per_example.mean() / gradient_accumulation_steps
    loss.backward()
    return loss, {"num_response_tokens": int(response_mask.sum().item())}
