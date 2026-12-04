"""Utilities (from HW3 posttrain/utils.py) plus LoRA support for 8B models."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_model_and_tokenizer(name, *, lora=False, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                             adapter=None, gradient_checkpointing=False, dtype=None):
    """Load a causal LM.

    lora=True   -> base weights in bf16 and frozen, small trainable LoRA adapter on top
                   (needed for 8B on one A40).
    adapter=dir -> load a previously trained LoRA adapter (for evaluation).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if dtype is None:
        dtype = torch.bfloat16 if (lora or adapter) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device())
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    elif lora:
        from peft import LoraConfig, get_peft_model
        if gradient_checkpointing:
            model.enable_input_require_grads()
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model, tok


def save_model(model, tok, out_dir):
    """LoRA: saves only the adapter (small). Full model: saves a bf16 copy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "peft_config"):
        model.save_pretrained(out_dir)
    else:  # bf16 copy on CPU; leaves the (possibly still training) model untouched
        state = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
        model.save_pretrained(out_dir, state_dict=state)
    tok.save_pretrained(out_dir)


def warmup_cosine(step, total, warmup_frac=0.05, min_ratio=0.0):
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


class JsonlLogger:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")
        self.t0 = time.time()

    def log(self, **kw):
        kw["time"] = round(time.time() - self.t0, 2)
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()
        print(kw, flush=True)


def env_info():
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.cuda.is_available(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
