# synth-senate-train

Fine-tuning and evaluation for the synth-senate project (CSE 595, Fall 2026): can an LLM predict
how an individual U.S. senator votes? One command-line tool, `senate-train`, used the same way on
NERSC Perlmutter, Great Lakes and a DGX Spark.

- **Input:** datasets built by `make-dataset` in [synth-senate](https://github.com/ikaryss/synth-senate),
  stored in the private Hugging Face repo `synth-senate/data` under `datasets/<name>/`.
- **Output:** for every run, predictions, metrics and the trained LoRA adapter, uploaded to the
  private repo `synth-senate/results` under `runs/<run_id>/`. Analysis runs on a laptop from there.

```
senate-train run S1-118-nikolai-C001035
  -> train (LoRA on meta-llama/Llama-3.1-8B, validating 4x per epoch)
  -> pick the best checkpoint on validation -> score val + test -> metrics -> upload
```

## Setup (once per machine)

**1. Code, packages, login.** Everyone also needs their own access to the gated
[meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) (request it on that page).

```bash
git clone https://github.com/hscoskun/synth-senate-train && cd synth-senate-train
uv sync                  # Linux GPU machines also get torch; Windows/Mac laptops don't
uv run hf auth login     # a token that can see the synth-senate org
```

**2. Machine notes.**

- **Perlmutter:** compute nodes cannot lock or mmap files in `$HOME`/CFS, so the venv, the model
  cache and the runs live on `$SCRATCH` (`setup` puts the cache and runs there). Put this in
  `~/.bashrc` *before* `uv sync` so each repo gets its own venv on `$SCRATCH`:
  ```bash
  export UV_CACHE_DIR=$SCRATCH/uv-cache
  export SALLOC_ACCOUNT=m4669_g SBATCH_ACCOUNT=m4669_g     # your NERSC GPU account
  uv() { UV_PROJECT_ENVIRONMENT="$SCRATCH/venvs/$(basename "$(git rev-parse --show-toplevel 2>/dev/null || pwd)")" command uv "$@"; }
  ```
  (Remove a global `export UV_PROJECT_ENVIRONMENT=...`: it would make every project share one venv.)
- **Great Lakes:** nothing extra; the class account, partition and paths go into the profile.
- **DGX Spark:** runs execute in your terminal, so start them inside `tmux`.

**3. Profile and checks.**

```bash
uv run senate-train setup --template perlmutter   # or greatlakes / dgx-spark / local
uv run senate-train smoke-test                    # ~10 min on a GPU; `senate-train status` shows PASS
```

`setup` asks a few questions (defaults in brackets) and writes `profile.yaml` (git-ignored), then
runs `senate-train check`: paths, packages, Hugging Face login and access, Slurm account and limits,
GPU and driver. Re-run `check` any time.

## Experiments

| Experiment | Command |
|---|---|
| S1: fine-tune on one senator | `senate-train run S1-…-<bioguide>` |
| P2: persona prompt + past votes, no training | `senate-train run S1-…-<bioguide> --recipe zeroshot` (P2 uses the same dataset as S1, see synth-senate `docs/experiments.md`) |
| G1: one pooled model, scored on the S1 senators | `senate-train run G1-… --recipe g1` |
| C3: repeat with other seeds | `senate-train run S1-… --seed 0 1 2` |

All runs of one experiment use the same recipe, whatever the machine.

## Daily flow

```bash
uv run senate-train datasets                        # what is on Hugging Face
uv run senate-train datasets S1-118-nikolai-C001035 # test baselines: the bar to beat
uv run senate-train fetch S1-A S1-B                 # login node: data + model (~16 GB, once)
salloc ...                                          # 30-min interactive GPU (estimate prints the line)
uv run senate-train estimate S1-A S1-B              # hours, cost, time limits; remembers this GPU's speed
exit
uv run senate-train run S1-A S1-B --dry-run         # optional: checks + one rendered prompt
uv run senate-train run S1-A S1-B                   # one Slurm job per run, time sized automatically
uv run senate-train status                          # progress; `status RUN` adds details and the log
```

- **Time limits:** `run` asks for 1.3x the measured estimate (rounded up to 15 min, capped by the
  QOS), not the maximum. A run that needs longer than one job (e.g. Great Lakes' 4 h) saves a
  checkpoint before the limit and continues in a new job by itself.
- **Interrupted** (crash, `scancel`, Ctrl-C): `senate-train resume RUN` continues from the last
  checkpoint. `senate-train cancel RUN` stops a job; `senate-train upload --all` retries uploads.
- **Run IDs:** `<dataset>__<recipe>__s<seed>[__<tag>]`, e.g. `S1-118-nikolai-C001035__lora__s0`.

## What a run does

1. **Train** a LoRA adapter (base weights frozen) for at most `train.epochs` epochs. It validates
   before training and 4x per epoch, saves the adapter each time, and **stops early** after 2
   validations without improvement. So the training length is chosen automatically, on validation
   data; the learning rate is fixed (2e-4).
2. **Select** the adapter with the lowest validation NLL (`train.select_by`).
3. **Evaluate** it on val and test: for each vote, the exact probability of " Yea" and " Nay"
   (no text generation). Saved every 128 examples, so this can span jobs too.
4. **Metrics + upload** to `synth-senate/results/runs/<run_id>/` (checkpoints stay local).

**Rule:** settings that apply to everyone (epochs, lr, selection rule) are chosen from validation
results and speed, never from test results.

**Prompt format:** the base Llama 3.1 has no chat template (and its chat special tokens were never
trained), so prompts are plain text: the dataset's system and user messages, then `Answer:`.
An Instruct model would use `prompt_format: chat_template`.

## Recipes and settings

Recipes are YAML files in `configs/recipes/`: `lora` (default), `zeroshot`, `g1`, `smoke`.
Change one setting with `--set` plus a `--tag` that names the variant:

```bash
senate-train run S1-118-nikolai-C001035 --set train.epochs=1 --tag 1ep
```

| Setting | Default | Meaning |
|---|---|---|
| `model` | `meta-llama/Llama-3.1-8B` | base model (its commit is pinned in each run) |
| `train.epochs` | 2 | upper bound; early stopping usually ends sooner |
| `train.early_stopping_patience` | 2 | validations without improvement before stopping |
| `train.evals_per_epoch` | 4 | plus one before training |
| `train.select_by` | `val_nll` | or `val_accuracy`, `val_balanced_accuracy` |
| `train.lr`, `train.batch_size` | 2e-4, 32 | examples per optimizer step (one per forward pass) |
| `train.lora` | r 16, alpha 32, dropout 0.05, all linear layers | |
| `train.max_val_examples` | 1000 | validation sample, stratified by senator |
| `eval.senators` | all | score only these senators (G1 uses the 6 S1 senators) |
| `max_prompt_tokens` | 16384 | longer prompts stop the run; nothing is cut silently |

## Results on a laptop

```bash
uv sync                               # no torch on Windows/Mac
uv run senate-train pull              # or: pull 'S1-*'   (adapters skipped; --adapters to include)
```

This downloads `runs/*` into `results/`, prints one table (accuracy, balanced accuracy, NLL,
accuracy on party-breaking votes, B1/B2 baselines) and writes `results/summary.csv`. Then:

```python
import pandas as pd
pred = pd.read_parquet("results/runs/S1-118-nikolai-C001035__lora__s0/predictions.parquet")
```

Columns and metric definitions: [docs/results.md](docs/results.md).

## Files

```
<workdir>/runs/<run_id>/          on the GPU machine (workdir is set in profile.yaml)
  run.yaml        settings, dataset + model commits, code commit (fixed at creation)
  state.json      progress of the stages (train, evaluate, upload) and jobs
  job.sh  logs/   the Slurm script and logs
  train_log.jsonl training steps and validations
  evals/ checkpoints/            one adapter per validation; resume state (local only)
  adapter/ best.json             the selected adapter and why
  predictions.parquet metrics.json
synth-senate/results              on Hugging Face
  runs/<run_id>/  the same, without evals/ and checkpoints/
  smoke/<user>-<machine>/        smoke-test runs
```

## Commands

| Command | Does |
|---|---|
| `setup [--template T]` | write `profile.yaml`, then `check` |
| `check` | is this machine ready (each problem comes with a fix) |
| `smoke-test` | toy data + a tiny model, end to end, expects PASS |
| `datasets [NAME...]` | list datasets on Hugging Face / test baselines of some |
| `fetch DATASET...` | download data + model, run the integrity checks |
| `estimate DATASET...` | time this GPU; hours, cost, time limits (inside `salloc`) |
| `run DATASET... [--recipe R] [--seed N...] [--set k=v --tag T] [--dry-run]` | create and submit runs |
| `status [RUN...]` | progress; with one run: details and the log |
| `resume RUN...` / `cancel RUN...` / `upload RUN...` | continue / stop / re-upload |
| `pull [PATTERN]` | laptop: download results and print the summary |

Every command has `--help`.

## Troubleshooting

- **"no access to the gated meta-llama/Llama-3.1-8B"**: request access on the model page (per person).
- **Out of GPU memory**: `estimate` reports peak memory at the longest prompt. On Perlmutter set
  `constraint: gpu&hbm80g` in `profile.yaml` for 80 GB A100s.
- **A job hit its time limit and did not continue**: `senate-train resume RUN`. `check` shows if your
  Slurm account forbids a job from queueing its next part.
- **"already exists with different settings"**: a changed setting needs a new name: `--tag NAME`.
- **"prompts are longer than max_prompt_tokens"**: rebuild the dataset with smaller limits, or raise
  `max_prompt_tokens` (with `--tag`).
- **Upload failed** (e.g. no internet on compute nodes): results are safe on disk;
  `senate-train upload --all` from the login node.

## Development

```bash
uv run pytest                    # no torch needed (laptop)
uv run --with torch==2.13.0 --with transformers==5.17.0 --with peft==0.22.0 \
       --with accelerate==1.15.0 pytest -m torch     # engine + end-to-end tests on CPU
uvx ruff check .
```

```
src/senate_train/  cli.py commands.py (commands), profile.py checks.py (machines), recipes.py,
                   data.py (datasets; no torch), hub.py (Hugging Face), pipeline.py (stages),
                   slurm.py, sizing.py (time estimates), metrics.py, toy.py,
                   engine/ (torch: model, score, train, evaluate, bench)
configs/recipes/   lora, zeroshot, g1, smoke
profiles/          perlmutter, greatlakes, dgx-spark, local
docs/              results.md (columns, metrics), decisions.md
```
