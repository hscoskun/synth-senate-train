# Accuracy by vote type

`vote_type_accuracy.py` computes test accuracy by vote type and by Congress,
party-break detection metrics and a copy baseline, for six single-senator experiments.
It compares zero-shot, LoRA fine-tuning, the party-line baseline (B2) and the copy
baseline. It reads the prediction files of existing runs and does not run any model.

## Command

```bash
uv run analysis/vote_type/vote_type_accuracy.py \
    --revision 9994cadd4fb66289a2940eedc3199810d1b23e85 \
    --data-revision cd6cc2ddadc756d75aec7c07142f061d7b1cf974
```

- The script declares its dependencies inline, so `uv run` installs them.
- It downloads `runs/<run ID>/predictions.parquet`, `metrics.json` and `run.yaml`
  from the Hugging Face dataset `synth-senate/results`, and the test splits and votes
  table from `synth-senate/data` (both private; log in with `hf auth login`), into the
  Hugging Face cache.
- `--revision` selects the `synth-senate/results` commit and `--data-revision` the
  `synth-senate/data` commit; the tables in `tables/` use the commits above.
- Optional: `--groups <yaml>` (default `groups.yaml`), `--out <dir>` (default
  `tables/`).

## Input runs

Only rows with `split == "test"` are used.

Zero-shot, `meta-llama/Llama-3.1-8B` without fine-tuning:

- `S1-118-saliha-K000383__zeroshot`
- `S1-118-saliha-S001181__zeroshot`
- `S1-118-saliha-C001095__zeroshot`
- `S1-118-nikolai-C001035__zeroshot`
- `S1-118-nikolai-W000805__zeroshot`
- `S1-118-nikolai-B001261__zeroshot`

LoRA, `meta-llama/Llama-3.1-8B` with LoRA fine-tuning, seed 0:

- `S1-118-saliha-K000383__lora__s0`
- `S1-118-saliha-S001181__lora__s0`
- `S1-118-saliha-C001095__lora__s0`
- `S1-118-nikolai-C001035__lora__s0`
- `S1-118-nikolai-W000805__lora__s0`
- `S1-118-nikolai-B001261__lora__s0`

## Vote-type groups

`groups.yaml` maps the roll-call `question` to a group:

| Group | Questions |
|---|---|
| Nominations | On the Nomination |
| Amendments | On the Amendment |
| Passage | On Passage of the Bill; On the Joint Resolution; On the Concurrent Resolution; On the Resolution |
| Cloture | On the Cloture Motion; On Cloture on the Motion to Proceed |
| Other procedural | every other question |

## Copy baseline

The copy baseline predicts the senator's own position on the newest earlier vote on the
same measure, when the prompt contains one, and Yea otherwise. It uses two extra
inputs from `synth-senate/data`:

- `datasets/<dataset>/test.jsonl` for each senator: `meta.same_measure_vote_ids`
  lists the earlier votes on the same measure that the prompt shows, newest first.
- `processed/votes/votes.parquet`: the senator's position on the newest of those
  votes.

The script also reports zero-shot, LoRA and B2 on only the votes with no earlier vote
on the same measure, and the share of votes with an earlier vote per vote-type group.

## Definitions

- **Accuracy:** the share of votes where `pred == gold`.
- **B2 (party line):** predicts the senator's caucus majority on the same roll call
  (`caucus_majority`). When the caucus is tied (`caucus_majority == "tie"`), B2
  predicts Yea.
- **Real break:** `breaks_with_caucus` is true. That is, the senator voted against
  the caucus majority.
- **Predicted break:** `pred != caucus_majority`.
- **Break recall:** the share of real breaks that are predicted breaks.
- **Break precision:** the share of predicted breaks that are real breaks.
- **Ties in break metrics:** tied votes have no defined break, so they are excluded
  from all break metrics.

The script stops without writing output if:

- its overall accuracy or B2 differs from a run's `metrics.json`;
- the groups do not cover every test vote;
- the group accuracies do not add up to the overall accuracy;
- a run's `run.yaml` names a different `synth-senate/data` commit than
  `--data-revision`;
- the test split's IDs or labels differ from the predictions.

## Output (`tables/`)

| File | Content |
|---|---|
| `runs.csv` | run IDs and the `synth-senate/results` and `synth-senate/data` commits |
| `sanity_check.csv` | overall accuracy and B2 per run, with the `metrics.json` values |
| `coverage_check.csv` | group coverage and add-up check per run |
| `accuracy_by_vote_type.csv` | n, accuracy, B2 and real breaks per senator, condition and group |
| `congress_by_group.csv` | the same per Congress, plus the Yea shares of gold, predictions and caucus majority |
| `break_detection.csv` | predicted and real break rate, break recall and precision per run |
| `votetype_table.csv`, `.tex` | `tab:votetype`: LoRA / B2 accuracy by vote type; LoRA in bold where its two-decimal value is higher than B2 |
| `majority_table.csv`, `.tex` | `tab:majority`: cloture accuracy by Congress (zero-shot, LoRA, B2) |
| `copy_baseline_overall.csv` | copy baseline, B2, zero-shot and LoRA accuracy per senator |
| `copy_baseline_by_group.csv` | the same per vote-type group |
| `no_earlier_vote.csv` | the same on votes with no earlier vote on the same measure |
| `same_measure_share.csv` | share of votes with an earlier vote, per senator and group, and the mean over senators |
| `copy_table.tex` | `tab:copy`: copy baseline, B2, zero-shot and LoRA on all votes and on votes with no earlier vote |

The `.tex` files use `booktabs`.
