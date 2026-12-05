"""Load the base model with a fresh LoRA adapter (training) or a saved one (evaluation)."""

from __future__ import annotations

import os
import platform
import random
import socket
from pathlib import Path

import numpy as np
import torch


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dtype_for(dev: torch.device) -> torch.dtype:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_tokenizer(model_dir: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)


def load_model(model_dir: Path, *, lora: dict | None = None, adapter: Path | None = None,
               trainable: bool = False, gradient_checkpointing: bool = False):
    """bf16 on GPU (fp32 on CPU), SDPA attention, loaded straight onto the GPU.

    lora=... adds a fresh trainable LoRA adapter (base weights frozen).
    adapter=dir loads a saved adapter (evaluation).
    """
    from transformers import AutoModelForCausalLM

    dev = device()
    kw = {"dtype": dtype_for(dev), "attn_implementation": "sdpa", "local_files_only": True}
    if dev.type == "cuda":
        kw["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kw)
    if dev.type != "cuda":
        model.to(dev)
    model.config.use_cache = False
    if trainable and gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    elif lora is not None:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                         target_modules=lora["target_modules"], task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    if not trainable:
        model.eval()
    return model


def trainable_parameters(model) -> tuple[int, int]:
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return train, total


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def env_info() -> dict:
    import importlib.metadata as md

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    info = {"host": socket.gethostname(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": ver("transformers"),
            "peft": ver("peft"), "cuda_available": torch.cuda.is_available(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 1e9, 1),
                    cuda=torch.version.cuda)
    return info
