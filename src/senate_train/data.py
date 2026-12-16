"""Load make-dataset splits (train/val/test jsonl) from Hugging Face or a local folder.

No torch here, so this file can be tested anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

HF_REPO = "synth-senate/data"


def resolve_dataset_dir(source: str) -> Path:
    """`source` is either a local folder or `hf:<path inside synth-senate/data>`.

    Example: hf:processed/datasets/S1-K000383   (exact HF path: ask Nikolai)
    """
    if source.startswith("hf:"):
        from huggingface_hub import snapshot_download

        sub = source[3:].strip("/")
        root = snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=[f"{sub}/*"])
        path = Path(root) / sub
    else:
        path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {path}")
    return path


def find_split_file(folder: Path, split: str) -> Path:
    for name in (f"{split}.jsonl", f"{split}.json"):
        if (folder / name).exists():
            return folder / name
    matches = sorted(folder.glob(f"*{split}*.jsonl"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"no unique {split} file in {folder}: {[p.name for p in matches]}")


def _split_messages(msgs):
    """Drop a trailing assistant turn (it holds the answer) and return the rest."""
    msgs = list(msgs)
    if msgs and msgs[-1].get("role") == "assistant":
        msgs = msgs[:-1]
    return msgs


def load_split(source: str, split: str, prompt_field="messages", answer_field="label"):
    """Return a list of {"id", "prompt", "answer", "meta"} dicts.

    Default format (make-dataset): {"id", "messages": [chat turns], "label": "Yea"/"Nay", "meta"}.
    The final assistant turn in `messages` is removed so the model never sees the answer.
    A plain-text prompt field (e.g. --prompt-field question --answer-field answer) also works.
    """
    path = find_split_file(resolve_dataset_dir(source), split)
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if prompt_field not in r or answer_field not in r:
                raise KeyError(f"{path.name} line {i + 1}: expected fields "
                               f"'{prompt_field}' and '{answer_field}', got {list(r)}")
            prompt = r[prompt_field]
            if isinstance(prompt, list):
                prompt = _split_messages(prompt)
            rows.append({"id": r.get("id", i), "prompt": prompt,
                         "answer": str(r[answer_field]).strip(), "meta": r.get("meta")})
    return rows


def format_prompt(prompt, tokenizer=None, chat_template=False, system=None) -> str:
    """prompt is either a list of chat turns (make-dataset) or a plain string.

    Chat turns always go through the model's chat template. A plain string uses the chat
    template if chat_template=True, otherwise becomes 'prompt + newline + Answer:'.
    """
    if isinstance(prompt, list):
        msgs = prompt
        if system and not any(m.get("role") == "system" for m in msgs):
            msgs = [{"role": "system", "content": system}] + msgs
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if chat_template:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return f"{prompt.rstrip()}\nAnswer:"


def render_plain(msgs) -> str:
    """Plain-text prompt for base models (no chat template): the turns' text separated by blank
    lines, then a newline and 'Answer:'. Same as senate-train-cli's render_prompt(..., "plain"),
    so base-model baselines see exactly the prompts the LoRA runs were trained on."""
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    return "\n\n".join(str(m["content"]).strip() for m in msgs) + "\nAnswer:"


def format_answer(answer: str, chat_template=False) -> str:
    """Plain mode puts a space before the answer ("Answer: Yea")."""
    return answer if chat_template else f" {answer}"


def label_counts(rows):
    out = {}
    for r in rows:
        out[r["answer"]] = out.get(r["answer"], 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
