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
git clone https://github.com/<owner>/synth-senate-train.git
cd synth-senate-train
bash slurm/setup_greatlakes.sh      # installs uv + packages
uv run hf auth login                # paste a Hugging Face token
```

Llama models are gated: request access on the model's Hugging Face page first.

## Running

`--data` is either a local folder or `hf:<path inside synth-senate/data>`.

```bash
# quick check on a few examples (any GPU job)
sbatch slurm/train.sbatch hf:<path> results/debug --max-train 64 --epochs 1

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
