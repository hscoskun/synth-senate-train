# Results format

Every finished run uploads `runs/<run_id>/` to the private Hugging Face dataset repo
`synth-senate/results`. `senate-train pull` downloads it (without adapters) into `results/`.

## `predictions.parquet`

One row per scored example and split (`val` and `test`).

| Column | Meaning |
|---|---|
| `id` | `<vote_id>:<bioguide_id>`, as in the dataset; join G1 and S1 runs on it |
| `split` | `val` or `test` |
| `gold` | the senator's actual vote: `Yea` / `Nay` |
| `pred` | the more likely answer |
| `correct` | `pred == gold` |
| `logp_yea`, `logp_nay` | log p(" Yea" \| prompt), log p(" Nay" \| prompt): exact, summed over the answer's tokens |
| `p_yea`, `p_nay` | the two probabilities normalized to sum to 1 |
| `answer_mass` | p(" Yea") + p(" Nay") before normalizing (how much the model "answers in format") |
| `n_prompt_tokens` | prompt length |
| `prompt_sha1` | hash of the prompt messages (equal prompts in G1 and S1 have equal hashes) |
| everything scalar from the dataset's `meta` | `vote_id`, `vote_date`, `bioguide_id`, `party`, `caucus`, `state`, `gender`, `age`, `years_in_senate`, `question`, `measure_type`, `majority_requirement`, `caucus_majority`, `breaks_with_caucus`, `party_line`, `margin`, ... (see synth-senate `docs/schema.md`) |

## `metrics.json`

`splits.val` and `splits.test`, each with:

| Key | Definition |
|---|---|
| `n` | examples |
| `accuracy` | share of correct predictions |
| `balanced_accuracy` | mean of `recall_yea` and `recall_nay` (accuracy on Yea votes and on Nay votes) |
| `nll` | mean -log p(gold) with p normalized over Yea/Nay (lower is better) |
| `brier` | mean (p_yea - [gold is Yea])² |
| `auc` | probability that a Yea vote gets a higher p_yea than a Nay vote |
| `answer_mass` | mean `answer_mass` |
| `gold_yea_share`, `pred_yea_share` | share of Yea in the labels / in the predictions |
| `breaks.n` | votes where the senator voted against the majority of the *other* members of their caucus (`caucus_majority` from the dataset; caucus ties are not counted) |
| `breaks.accuracy_on_breaks` | accuracy on those votes (RQ2) |
| `breaks.precision`, `breaks.recall` | of *predicted* breaks (prediction != caucus majority) against actual breaks; high recall with low precision means the model guesses breaks randomly |
| `breaks.predicted_rate`, `breaks.actual_rate` | how often the model predicts a break vs how often the senator breaks (homogenization: predicted rate far below actual) |
| `baselines.always_yea` | B1: accuracy of always answering Yea, on the same rows |
| `baselines.caucus_majority` | B2: accuracy of voting with the caucus majority (ties count as Yea), on the same rows |

Also:

- `tuned_threshold`: the same test metrics when Yea is predicted for p_yea >= t, with t chosen on
  val for the best balanced accuracy (useful for zero-shot runs, which lean towards Yea).
- `by_senator` (runs with several senators, e.g. G1): the test metrics per senator.
- `selected_adapter`: the validation result of the adapter that was evaluated.

All metrics can be recomputed from `predictions.parquet` with `senate_train.metrics.compute_metrics`
(no torch needed).

## Other files

| File | Content |
|---|---|
| `run.yaml` | the resolved recipe, dataset name + commit, model + commit, seed, code commit and whether it had uncommitted changes, user, machine |
| `best.json` | every validation (step, loss, nll, accuracy, balanced accuracy) and which one was selected |
| `train_log.jsonl` | one line per training step (loss, lr, grad norm, tokens/s, ETA) and per validation |
| `state.json` | stage progress, Slurm jobs, segments |
| `env.json` | host, GPU, library versions, Slurm job id, per job segment |
| `adapter/` | the selected LoRA adapter: `PeftModel.from_pretrained(base_model, "adapter")` |
