"""Recipes: model + training + evaluation settings (configs/recipes/<name>.yaml).

A recipe may `extends:` another; `--set key=value` overrides any setting. Unknown keys and
wrong types stop with a clear message, so a typo never silently changes an experiment.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from senate_train import REPO_ROOT

RECIPES_DIR = REPO_ROOT / "configs" / "recipes"

DEFAULTS: dict[str, Any] = {
    "model": "meta-llama/Llama-3.1-8B",
    "model_revision": None,
    "prompt_format": "plain",
    "choices": ["Yea", "Nay"],
    "max_prompt_tokens": 16384,
    "train": {
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
        "epochs": 2,
        "early_stopping_patience": 2,
        "evals_per_epoch": 4,
        "eval_at_start": True,
        "select_by": "val_nll",
        "lr": 2.0e-4,
        "warmup_ratio": 0.05,
        "weight_decay": 0.0,
        "batch_size": 32,
        "grad_clip": 1.0,
        "gradient_checkpointing": True,
        "max_val_examples": 1000,
        "max_train_examples": None,
        "checkpoint_minutes": 30,
        "max_steps": None,
    },
    "eval": {
        "splits": ["val", "test"],
        "senators": None,
        "max_examples_per_senator": None,
        "chunk_size": 128,
    },
}

# Keys that may be null, and the type they have when they are not.
NULLABLE: dict[str, type] = {
    "model_revision": str,
    "train": dict,
    "train.early_stopping_patience": int,
    "train.max_val_examples": int,
    "train.max_train_examples": int,
    "train.max_steps": int,
    "eval.senators": list,
    "eval.max_examples_per_senator": int,
}
ENUMS = {
    "prompt_format": ("plain", "chat_template"),
    "train.select_by": ("val_nll", "val_accuracy", "val_balanced_accuracy"),
}
# Keys that accept more than one type.
MULTI: dict[str, tuple[type, ...]] = {"train.lora.target_modules": (str, list)}


class RecipeError(Exception):
    pass


def recipe_names() -> list[str]:
    return sorted(p.stem for p in RECIPES_DIR.glob("*.yaml"))


def _recipe_file(name: str) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    p = RECIPES_DIR / f"{name}.yaml"
    if not p.exists():
        raise RecipeError(f"unknown recipe {name!r}; choose from {recipe_names()} or give a "
                          "path to a .yaml file")
    return p


def _deep_merge(base: Any, over: Any) -> Any:
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def _load_chain(name: str, seen: tuple[str, ...] = ()) -> dict:
    if name in seen:
        raise RecipeError(f"recipe `extends` loop: {' -> '.join(seen + (name,))}")
    raw = yaml.safe_load(_recipe_file(name).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise RecipeError(f"recipe {name!r} must be a YAML mapping")
    parent = raw.pop("extends", None)
    base = _load_chain(parent, seen + (name,)) if parent else {}
    return _deep_merge(base, raw)


def parse_override(text: str) -> tuple[list[str], Any]:
    """'train.lr=1e-4' -> (['train', 'lr'], 0.0001). Values are read as YAML."""
    if "=" not in text:
        raise RecipeError(f"--set needs key=value, got {text!r}")
    key, raw = text.split("=", 1)
    value = yaml.safe_load(raw) if raw.strip() else None
    return [k for k in key.strip().split(".") if k], value


def _set(cfg: dict, keys: list[str], value: Any) -> None:
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def _coerce(value: Any, expected: type, key: str) -> Any:
    if expected is float and isinstance(value, (int, str)) and not isinstance(value, bool):
        try:
            return float(value)
        except ValueError:
            pass
    if expected is int and isinstance(value, float) and value.is_integer():
        return int(value)
    if expected is list and isinstance(value, str):  # eval.senators=C001035,B001261
        return [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
        raise RecipeError(f"{key} must be {expected.__name__}, got {value!r}")
    return value


def _validate(cfg: dict, spec: dict, prefix: str = "") -> dict:
    unknown = sorted(set(cfg) - set(spec))
    if unknown:
        where = f" in {prefix[:-1]!r}" if prefix else ""
        raise RecipeError(f"unknown recipe keys{where}: {unknown}; allowed: {sorted(spec)}")
    out = {}
    for key, default in spec.items():
        full = prefix + key
        value = cfg.get(key, copy.deepcopy(default))
        if value is None:
            if default is not None and full not in NULLABLE:
                raise RecipeError(f"{full} cannot be null")
            out[key] = None
            continue
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise RecipeError(f"{full} must be a mapping")
            out[key] = _validate(value, default, full + ".")
            continue
        if full in MULTI:
            if not isinstance(value, MULTI[full]):
                raise RecipeError(f"{full} must be one of {[t.__name__ for t in MULTI[full]]}")
            out[key] = value
            continue
        expected = type(default) if default is not None else NULLABLE[full]
        value = _coerce(value, expected, full)
        if full in ENUMS and value not in ENUMS[full]:
            raise RecipeError(f"{full} must be one of {ENUMS[full]}, got {value!r}")
        out[key] = value
    return out


def resolve(name: str, overrides: list[str] | tuple[str, ...] = ()) -> dict:
    """Recipe file chain + --set overrides -> a complete, validated config."""
    cfg = _load_chain(name)
    if "train" in cfg and isinstance(cfg["train"], dict):
        cfg["train"] = _deep_merge(DEFAULTS["train"], cfg["train"])
    for text in overrides:
        keys, value = parse_override(text)
        if not keys:
            raise RecipeError(f"--set needs a key, got {text!r}")
        if keys[0] == "train" and cfg.get("train") is None and len(keys) > 1:
            raise RecipeError(f"recipe {name!r} has no training; cannot set {'.'.join(keys)}")
        _set(cfg, keys, value)
    resolved = _validate(cfg, DEFAULTS)
    if resolved["train"] is not None:
        t = resolved["train"]
        for k in ("epochs", "batch_size", "evals_per_epoch"):
            if t[k] < 1:
                raise RecipeError(f"train.{k} must be >= 1")
    if not resolved["choices"] or len(set(resolved["choices"])) != len(resolved["choices"]):
        raise RecipeError("choices must be distinct and non-empty")
    return resolved


def config_hash(dataset: str, recipe_name: str, recipe: dict, seed: int | None) -> str:
    """Identity of a run: same hash = same experiment. Used to refuse mixing settings."""
    blob = json.dumps({"dataset": dataset, "recipe": recipe_name, "config": recipe,
                       "seed": seed}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def run_id(dataset: str, recipe_name: str, seed: int | None, tag: str | None = None) -> str:
    """<dataset>__<recipe>__s<seed>[__<tag>]; recipes without training have no seed part."""
    recipe_part = Path(recipe_name).stem
    parts = [dataset, recipe_part] + ([f"s{seed}"] if seed is not None else [])
    if tag:
        if not all(ch.isalnum() or ch in "-_." for ch in tag):
            raise RecipeError(f"--tag may use letters, digits, '-', '_', '.', got {tag!r}")
        parts.append(tag)
    return "__".join(parts)
