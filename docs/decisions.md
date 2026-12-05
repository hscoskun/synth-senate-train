# Decisions (training repo)

Short records of design choices and why. Add new ones at the end. Data decisions live in
synth-senate `docs/decisions.md`.

## T1. One CLI, profiles per machine
- 2026-12-05 · accepted
- Decision: `senate-train` with the same commands everywhere. Machine differences (Slurm account,
  partition, QOS, time limit, paths) live in a git-ignored `profile.yaml` written by `setup` from a
  template in `profiles/`. Jobs are rendered from the profile; the same `_job` runs everywhere.
- Why: three people on three machines (Perlmutter, Great Lakes, DGX Spark). Hand-written sbatch
  files per cluster drift apart.

## T2. Our own compact training loop, not `transformers.Trainer`
- 2026-12-05 · accepted
- Decision: one example per forward pass, gradient accumulation, explicit atomic checkpoints and
  exact resume (adapter, optimizer, counters, RNG; data order from (seed, epoch)).
- Why: the custom loss would interact badly with Trainer v5.17's loss scaling under gradient
  accumulation, and a half-written Trainer checkpoint can block resume. Our resume is tested:
  stopping after step k and resuming gives the same adapter as not stopping.

## T3. Exact choice scoring with `logits_to_keep`
- 2026-12-05 · accepted
- Decision: log p(choice | prompt) summed over the choice's tokens, computing logits only at the
  answer positions. Single-token choices are read where the answer starts; each multi-token choice
  needs one pass. Training loss = -log p(gold) from the same function.
- Why: 8k-token prompts; full-vocabulary logits for every position cost ~10 GB per example. For
  Llama 3 in the plain format `" Yea"` = 2 tokens and `" Nay"` = 1, so one pass scores both.

## T4. Plain-text prompts for the base model
- 2026-12-05 · accepted
- Decision: `prompt_format: plain` (system + user text, then `Answer:`; answer `" Yea"`/`" Nay"`).
- Why: `meta-llama/Llama-3.1-8B` has no chat template, and its chat header tokens have ~zero
  embeddings; LoRA on linear layers does not train embeddings.

## T5. Training length chosen on validation
- 2026-12-05 · accepted
- Decision: up to `train.epochs` (2), validation before training and 4x per epoch, early stopping
  after 2 validations without improvement, the adapter with the lowest validation 2-way NLL is
  evaluated. Learning rate fixed. Test results are never used to choose settings.
- Why: no time for sweeps; NLL is smoother than accuracy on ~170 validation examples.

## T6. Results in a separate Hugging Face repo
- 2026-12-05 · accepted
- Decision: private dataset repo `synth-senate/results`, `runs/<run_id>/` with predictions, metrics,
  logs and the selected adapter; checkpoints and per-validation adapters stay on the GPU machine.
- Why: the data repo belongs to the data owners; one place for all results; laptops can download
  everything except adapters.

## T7. Jobs sized from measurements and continued automatically
- 2026-12-05 · accepted
- Decision: `estimate` times the real model on the GPU and fits seconds per example as a function of
  prompt length; `run` requests 1.3x the estimate (rounded up to 15 min, capped by the QOS). Before
  the limit a job saves and queues its next part (`scontrol requeue`, else `sbatch --dependency`).
- Why: Great Lakes' 4 h class jobs are shorter than an S1 run with ~8k-token prompts; short requests
  also start sooner.
