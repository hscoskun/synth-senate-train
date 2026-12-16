# synth-senate-train

Fine-tuning and evaluation for the synth-senate project (CSE 595, Fall 2026).
Adapted from the HW3 post-training pipeline (SFT part). Datasets come from
[`ikaryss/synth-senate`](https://github.com/ikaryss/synth-senate) `make-dataset`, read directly from
the Hugging Face dataset `synth-senate/data`.

## How it works

- **Input:** a `make-dataset` folder with `train.jsonl`, `val.jsonl`, `test.jsonl`. Each line is
  `{id, messages, label, meta}`: `messages` is the chat prompt (its final assistant turn, which
  holds the answer, is dropped before training/scoring), `label` is `Yea` / `Nay`, and `meta` is
  copied into the predictions for analysis. Plain-text prompts also work with
  `--prompt-field question --answer-field answer`.
- **Training (`scripts/run_sft.py`):** supervised fine-tuning on the answer tokens only. With
  `--lora`, the base model stays frozen and a small LoRA adapter is trained (needed for 8B on
  one A40).
- **Prediction (`scripts/evaluate.py`):** no free-text generation. For each vote, the model
  scores `Yea` and `Nay` and picks the more likely one. This works for both the untrained model
  (baselines, prompting experiments) and fine-tuned adapters.
- **Outputs:** `predictions.jsonl` (id, gold, pred, scores, correct, meta) and `metrics.json`
  (accuracy, per-label accuracy, macro accuracy, always-Yea / always-Nay baselines).

## Setup on Great Lakes (once)

```bash
git clone https://github.com/hscoskun/synth-senate-train.git
cd synth-senate-train
bash slurm/setup_greatlakes.sh      # installs uv + packages
uv run hf auth login                # paste a Hugging Face token
```

Llama models are gated: request access on the model's Hugging Face page first.

## Running

`--data` is either a local folder or `hf:<path inside synth-senate/data>`.

Add `--time=00:30:00` (before the script name) for short jobs; they get a GPU sooner than the
default 4-hour request.

```bash
# smoke test with made-up data (no Hugging Face login needed), ~5 min
uv run python scripts/make_toy_data.py
sbatch --time=00:30:00 slurm/train.sbatch data/toy_easy results/toy --model Qwen/Qwen2.5-0.5B-Instruct --epochs 4 --eval-every 5
sbatch --time=00:30:00 slurm/eval.sbatch data/toy_easy results/toy/eval --model Qwen/Qwen2.5-0.5B-Instruct --adapter results/toy/final
# expected: val_acc and test accuracy reach 1.0

# fine-tune (S1/S2)
sbatch slurm/train.sbatch hf:<path> results/S1-<bioguide>

# evaluate the trained adapter
sbatch slurm/eval.sbatch hf:<path> results/S1-<bioguide>/eval --adapter results/S1-<bioguide>/final

# evaluate the model with no training (B/P experiments)
sbatch slurm/eval.sbatch hf:<path> results/P1-<bioguide>
```

Training writes the last model to `<out>/final` and the model from the eval step with the best
val accuracy (ties broken by lower val loss) to `<out>/best`; the chosen step is in
`<out>/best/best.json` and the log. Pass either one to `--adapter`.

Logs go to `logs/`. Only one GPU job at a time on the class account; max 4 hours.

Useful options: `--model` (default `meta-llama/Llama-3.1-8B-Instruct`), `--chat-template`
(on by default in the sbatch files), `--max-prompt-tokens` (default 16384; long prompts are cut
from the left so the vote question stays), `--choices` (default `Yea,Nay`).

## Baselines (untrained model, with and without "thinking")

The G1-118 test split (118th Congress, 2024 votes) is ~32k votes with ~2.6k-token prompts, too slow for CoT on all of it.
The baselines therefore use a fixed, seeded sample of 2,000 test votes, stratified by senator.
Party-break votes are over-sampled to 20% of the sample, and metrics are weighted back to the
full split. All conditions use vLLM (`scripts/generate_eval.py`):

| ID | Mode | What it is |
|---|---|---|
| B-lp | `--mode logprob` | No thinking: compare log P(Yea) and log P(Nay), the same rule as `evaluate.py` |
| B-direct | `--mode direct` | No thinking: greedy generation with the dataset prompt, then parse Yea/Nay |
| B-cot | `--mode cot` | Thinking: the model reasons step by step, then ends with `Final answer: Yea/Nay` |

Llama-3.1-Instruct has no built-in thinking mode, so "thinking" here means chain-of-thought
prompting.

**B-cot-base** is the same thinking baseline on the *base* `meta-llama/Llama-3.1-8B`, the model the
LoRA runs in `senate-train-cli` fine-tune. Add `--model meta-llama/Llama-3.1-8B --prompt-format plain`.
Prompts are rendered as plain text exactly as in senate-train-cli. The model reasons after
`Answer: Let's think step by step.` until it writes "Final answer" (or hits 512 tokens). Then
`" Yea"`/`" Nay"` are scored by log-prob after `\nFinal answer:`, so no answers are left unparsed.
`stopped_at_final_rate` in `metrics.json` is the share of rows where the model reached
"Final answer" by itself.

```bash
for d in S1-118-nikolai-B001261 S1-118-nikolai-C001035 S1-118-saliha-C001095 \
         S1-118-saliha-K000383 S1-118-saliha-S001181 S1-118-nikolai-W000805; do
  sbatch --time=01:00:00 slurm/gen_eval.sbatch data/$d results/S1-${d##*-}/B-cot-base \
      --mode cot --model meta-llama/Llama-3.1-8B --prompt-format plain
done
```

```bash
# once, anywhere with the dataset on disk (no GPU; streams the 4 GB test file, ~minutes)
python scripts/make_eval_sample.py --src ../synth-senate/data/datasets/G1-118-serra-all \
    --n 2000 --seed 0 --out data/G1-118-test-sample-2k
# copy data/G1-118-test-sample-2k to Great Lakes, then on a login node, once:
uv sync --extra vllm
# one job at a time
sbatch slurm/gen_eval.sbatch data/G1-118-test-sample-2k results/baselines/B-lp     --mode logprob
sbatch slurm/gen_eval.sbatch data/G1-118-test-sample-2k results/baselines/B-direct --mode direct
sbatch slurm/gen_eval.sbatch data/G1-118-test-sample-2k results/baselines/B-cot    --mode cot
# report (CPU only)
uv run python scripts/compare_baselines.py --sample data/G1-118-test-sample-2k \
    --runs B-lp=results/baselines/B-lp B-direct=results/baselines/B-direct B-cot=results/baselines/B-cot \
    --out results/baselines        # -> results/baselines/report.md, report.json
```

Before the full runs, do a short test with `--limit 20 --time=00:30:00` per mode. Check that the
B-cot outputs end with a parseable `Final answer:` line (`unparsed_rate` in `metrics.json`).
To check that B-lp matches the HF scorer, run `scripts/evaluate.py --limit 30` on the same
folder and compare `pred` in the two `predictions.jsonl` files.

## Layout

```
src/senate_train/  common.py (log-probs, masking), sft.py (loss step), utils.py (model loading,
                   LoRA, logging), data.py (dataset loading/formatting), scoring.py (Yea/Nay scoring)
                   metrics.py (accuracy, F1, CIs), parsing.py (vote from generated text)
scripts/           run_sft.py, evaluate.py, generate_eval.py (vLLM), make_eval_sample.py,
                   compare_baselines.py
slurm/             setup_greatlakes.sh, train.sbatch, eval.sbatch, gen_eval.sbatch
tests/             uv run pytest
```
