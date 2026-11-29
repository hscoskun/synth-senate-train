# synth-senate-train

Fine-tuning and evaluation for the synth-senate project (CSE 595, Fall 2026).
Adapted from the HW3 post-training pipeline (SFT part). Datasets come from
[`ikaryss/synth-senate`](https://github.com/ikaryss/synth-senate) `make-dataset`, read directly from
the Hugging Face dataset `synth-senate/data`.

## How it works

- **Input:** a dataset folder with `train.jsonl`, `val.jsonl`, `test.jsonl`. Each line has a
  `question` (the prompt) and an `answer` (`Yea` / `Nay`). Field names can be changed with
  `--prompt-field` / `--answer-field`.
- **Training (`scripts/run_sft.py`):** supervised fine-tuning on the answer tokens only. With
  `--lora`, the base model stays frozen and a small LoRA adapter is trained (needed for 8B on
  one A40).
- **Prediction (`scripts/evaluate.py`):** no free-text generation. For each vote, the model
  scores `Yea` and `Nay` and picks the more likely one. This works for both the untrained model
  (baselines, prompting experiments) and fine-tuned adapters.
- **Outputs:** `predictions.jsonl` (id, gold, pred, scores, correct) and `metrics.json`
  (accuracy, per-label accuracy, macro accuracy, always-Yea / always-Nay baselines).

## Setup on Great Lakes (once)

```bash
git clone https://github.com/hscoskun/synth-senate-train.git
cd synth-senate-train
bash slurm/setup_greatlakes.sh      # installs uv + packages
uv run hf auth login                # paste a Hugging Face token
```

Llama models are gated: request access on the model's Hugging Face page first.

Notes from the first setup:
- The repo pins Python 3.12 (`.python-version`) and uv's own Python build. Great Lakes' system
  Python lacks the C headers that PyTorch/Triton need on GPU nodes, which crashes training.
  If you set up before this fix: `rm -rf .venv && uv sync`.
- `/home` is limited to 80 GB and Llama-8B is ~16 GB. If your home is nearly full, point the
  model cache to scratch before running: `export HF_HOME=/scratch/<path>/huggingface`
  (add it to `~/.bashrc` to keep it). Check usage with `home-quota`.

## Running

`--data` is either a local folder or `hf:<path inside synth-senate/data>`.

Add `--time=00:30:00` (before the script name) for short jobs; they get a GPU sooner than the
default 4-hour request.

```bash
# smoke test with made-up data (no Hugging Face login needed), ~5 min
uv run python scripts/make_toy_data.py
sbatch --time=00:30:00 slurm/train.sbatch data/toy_easy results/toy --model Qwen/Qwen2.5-0.5B-Instruct --epochs 4 --eval-every 5
sbatch --time=00:30:00 slurm/eval.sbatch data/toy_easy results/toy/eval --model Qwen/Qwen2.5-0.5B-Instruct --adapter results/toy/final
# expected: val_acc and test accuracy reach 1.0 (tested 2026-11-29 on spgpu)

# fine-tune (S1/S2)
sbatch slurm/train.sbatch hf:<path> results/S1-<bioguide>

# evaluate the trained adapter
sbatch slurm/eval.sbatch hf:<path> results/S1-<bioguide>/eval --adapter results/S1-<bioguide>/final

# evaluate the model with no training (B/P experiments)
sbatch slurm/eval.sbatch hf:<path> results/P1-<bioguide>
```

Logs go to `logs/`. Only one GPU job at a time on the class account; max 4 hours.

Useful options: `--model` (default `meta-llama/Llama-3.1-8B-Instruct`), `--chat-template`
(on by default in the sbatch files), `--max-prompt-tokens` (default 3072; long prompts are cut
from the left so the vote question stays), `--choices` (default `Yea,Nay`).

## Layout

```
src/senate_train/  common.py (log-probs, masking), sft.py (loss step), utils.py (model loading,
                   LoRA, logging), data.py (dataset loading/formatting), scoring.py (Yea/Nay scoring)
scripts/           run_sft.py, evaluate.py
slurm/             setup_greatlakes.sh, train.sbatch, eval.sbatch
tests/             uv run pytest
```
