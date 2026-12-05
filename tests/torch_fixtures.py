"""A tiny random Llama + tokenizer built offline, for the torch tests (CPU is enough)."""

from __future__ import annotations

from pathlib import Path

from senate_train import recipes
from senate_train.data import load_split, render_prompt
from senate_train.rundir import Run
from senate_train.toy import write_toy


def build_tiny_model(dest: Path) -> Path:
    import torch
    import transformers
    from tokenizers import ByteLevelBPETokenizer

    toy = write_toy(dest / "toy-for-tokenizer", n_train=60, n_val=4, n_test=4)
    texts = [render_prompt(e.messages) + " Yea" for e in load_split(toy, "train")]
    texts += [" Yea Nay"] * 3
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts, vocab_size=400, min_frequency=1,
                            special_tokens=["<s>", "</s>"])
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer,
                                               bos_token="<s>", eos_token="</s>")
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=1024,
                                   bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg)
    out = dest / "tiny-llama"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def tiny_overrides(model_dir: Path) -> list[str]:
    return [f"model={model_dir}", "max_prompt_tokens=1024", "train.batch_size=4",
            "train.epochs=1", "train.lora.r=4", "train.lora.alpha=8", "train.lr=1e-2"]


def make_run(where: Path, model_dir: Path, dataset: Path, recipe_name: str = "lora",
             extra: tuple[str, ...] = ()) -> Run:
    over = tiny_overrides(model_dir)
    if recipe_name == "zeroshot":
        over = [o for o in over if not o.startswith("train.")]
    recipe = recipes.resolve(recipe_name, over + list(extra))
    config = {"run_id": "tiny", "config_hash": "x",
              "dataset": {"name": "toy", "ref": str(dataset), "local": True,
                          "revision": "local"},
              "recipe_name": recipe_name, "recipe": recipe, "seed": 0,
              "model": {"name": str(model_dir), "revision": "local"},
              "upload_path": "runs/tiny", "created_by": {"user": "t", "machine": "cpu"}}
    return Run.create(where, config)
