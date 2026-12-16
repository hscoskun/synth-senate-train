# Baselines: Llama-3.1-8B-Instruct, no training (2026-12-05)

No thinking = log-prob scoring (one-word generation gives practically identical answers). Thinking = chain-of-thought prompt, then "Final answer: Yea/Nay".
Party line = predict the senator's caucus majority (uses other senators' votes on the same roll call; reference only).

## G1-118 (118th Congress, all senators), test = 2024 votes

| Sample | Party line | No thinking | Thinking | Base: no thinking | Base: thinking | Breaks: no thinking | Breaks: thinking | Breaks: base no thinking | Breaks: base thinking |
|---|---|---|---|---|---|---|---|---|---|
| 2k, weighted to the full test set (`baselines/report.md`) | 92.6 | 85.8 | 83.6 | 75.1 | 68.4 | 66.0 | 67.2 | 59.0 | 58.8 |
| 2k balanced, 50% breaks, unweighted (`balanced/report.md`) | 50.0 | 77.7 | 76.8 | 68.0 | 62.6 | 68.4 | 70.6 | 59.5 | 55.8 |

Base = base `meta-llama/Llama-3.1-8B` with plain-text prompts (B-lp-base, B-cot-base, 2026-12-15), same method as the single-senator B-cot-base runs below (thinking: frequency penalty 0.5, at most 512 tokens).
- The base model is 9.7–17.4 points below Instruct (McNemar p < 1e-14 for every base vs Instruct pair).
- It leans Yea: 85–87% Yea predicted without thinking and 76–78% with thinking, vs 61% (weighted) and 57% (balanced) gold.
- Thinking hurts the base model further: −6.7 (weighted) and −5.4 (balanced), p < 1e-5. About 10% of thinking answers hit the 512-token limit (197 and 209 of 2,000).

## G1-118 combined: average of the weighted and balanced 2k samples

One number per run: the mean of weighted-2k accuracy (realistic vote mix) and balanced-2k accuracy (50% party breaks), so both count equally.
- 95% CIs and p-values come from a bootstrap that resamples each sample separately (5,000 draws; `scripts/average_reports.py`, output `results/G1-118-8010/report-base-average.json`).
- 242 votes are in both samples; the bootstrap treats the samples as independent, so the CIs are slightly too narrow.
- Reference rules: party line averages 71.3 (92.6 and 50.0), always-Yea 58.9.

| Run | Model | Training | Avg accuracy | Weighted 2k | Balanced 2k | Avg on party breaks |
|---|---|---|---|---|---|---|
| B-lp | Instruct | none, no thinking | 81.7 [80.5, 82.9] | 85.8 | 77.7 | 67.2 |
| B-cot | Instruct | none, thinking | 80.2 [78.9, 81.4] | 83.6 | 76.8 | 68.9 |
| B-lp-base | base | none, no thinking | 71.5 [70.1, 72.9] | 75.1 | 68.0 | 59.2 |
| B-cot-base | base | none, thinking | 65.5 [63.9, 67.0] | 68.4 | 62.6 | 57.3 |
| run 1 | Instruct | LoRA, G1-118-balanced | 81.4 [80.2, 82.6] | 84.6 | 78.2 | 69.7 |
| run 2 | Instruct | LoRA, G1-118-8010 | 83.5 [82.4, 84.6] | 88.1 | 79.0 | 67.8 |
| **run 3** | base | LoRA (CLI `g1`), G1-118-8010 | **83.7 [82.6, 84.8]** | 87.8 | 79.6 | 69.3 |

| Comparison | Difference in avg accuracy | 95% CI | p |
|---|---|---|---|
| run 3 − run 2 | +0.2 | [−0.7, +1.1] | 0.71 |
| run 3 − run 1 | +2.3 | [+1.2, +3.4] | < 0.001 |
| run 3 − B-lp | +1.9 | [+0.9, +3.0] | < 0.001 |
| run 2 − B-lp | +1.8 | [+0.8, +2.7] | < 0.001 |
| run 3 − B-lp-base | +12.1 | [+10.5, +13.8] | < 0.001 |
| B-lp-base − B-lp | −10.2 | [−11.8, −8.5] | < 0.001 |
| B-cot-base − B-lp-base | −6.1 | [−7.6, −4.5] | < 0.001 |

## Single senators, full test set (2024-01 to 2026-11, 118th + 119th Congress)

| Senator | Votes | Break rate | Party line | No thinking | Thinking | Base: thinking | Breaks: no thinking | Breaks: thinking | Breaks: base thinking |
|---|---|---|---|---|---|---|---|---|---|
| Cotton (R-AR) | 1241 | 1.4% | 98.6 | 89.1 | 85.4 | 69.3 | 64.7 | 64.7 | 23.5 |
| Barrasso (R-WY) | 1226 | 1.6% | 98.4 | 87.2 | 85.7 | 70.4 | 65.0 | 60.0 | 35.0 |
| Warner (D-VA) | 1216 | 7.7% | 92.3 | 85.0 | 80.8 | 59.4 | 63.8 | 70.2 | 70.2 |
| King (I-ME) | 1251 | 9.7% | 90.3 | 82.5 | 75.7 | 62.7 | 67.8 | 76.9 | 74.4 |
| Shaheen (D-NH) | 1218 | 10.4% | 89.6 | 82.8 | 74.9 | 61.2 | 70.9 | 71.7 | 77.2 |
| Collins (R-ME) | 1277 | 21.8% | 78.2 | **85.0** | 81.6 | 65.9 | 72.7 | 73.7 | 58.6 |

Per-run details (CIs, per-label, margin/party breakdowns, McNemar, sample CoT outputs): `results/<experiment>/report.md`.

### Base model (Llama-3.1-8B, no training) with thinking (B-cot-base, 2026-12-15)

The B-cot-base columns above use the base model that the `senate-train-cli` LoRA runs fine-tune. Prompts are the plain-text format used there (no chat template), so the numbers can be compared with those runs. Output: `results/S1-<bioguide>/B-cot-base/`.

How it works:
- The model reasons after `Answer: Let's think step by step.`, using greedy decoding with frequency penalty 0.5 and at most 512 tokens.
- Then `\nFinal answer:` is appended, and `" Yea"` / `" Nay"` are scored by log-prob. Nothing is left unparsed.
- Without the penalty, 18 of 20 smoke-test generations looped until the token limit. The penalty was chosen on loop and finishing rates from 40 Collins test votes, not on accuracy.
- With the penalty, the model reached "Final answer" by itself on 83–91% of votes. Another 7–13% hit the 512-token limit and got a forced answer.

Takeaways:
- **Far below Instruct:** B-cot-base is 59–70% accurate, 13–21 points below Instruct with thinking for every senator. McNemar p < 1e-16 for all six.
- **Below the party line everywhere** by 12–33 points.
- **Above always-Yea** for five of six senators (Collins is the exception, where always-Yea scores 77.1).
- **Leans Yea:** it predicts Yea on 73–77% of votes, while these senators vote Yea on 50–64% of them. Collins is the exception, at 65% predicted against 77% actual.
- **Party breaks follow from that lean, not from skill.**
  - Democratic-caucus senators: their breaks are 87–98% Yea votes, so the Yea lean scores 70–77% on them, about the same as Instruct.
  - Cotton: 11 of his 17 breaks are Nay votes, and the model gets 4 of 17 right. Barrasso has only 20 breaks.
- **The reasoning often invents facts,** such as a nominee's employer or the senator's loyalty percentage.
- **Meaning for the trainings:** the LoRA runs start from a model that can't do this task well by in-context reasoning alone.

## First training run: LoRA SFT on G1-118-balanced (2026-12-06)

The training data is `data/G1-118-balanced`, sampled from G1-118-serra-all.
- Each split is half party breaks and half other votes.
- Train has 1,034 votes (Jan–Jun 2023), val has 1,071 (Jul–Dec 2023), and test has the same 2,000 balanced votes as the baselines (2024).
- Train and val sizes are scaled from the original split sizes.

Model and settings: Llama-3.1-8B-Instruct with the chat template, using main's `run_sft.py`.
- LoRA r=16, alpha=32, applied to all linear layers.
- Learning rate 2e-4 with a cosine schedule.
- 2 epochs, batch 32, so 64 steps.
- A val check every 8 steps on 400 val votes.

Job 382479 took 3h45m: about 100 s per step plus about 15 minutes per val check.

| Step | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| val acc | 78.5 | **78.25** | 78.0 | 76.5 | 76.75 | 77.5 | 78.25 | 77.75 | 77.75 |
| val loss | 0.224 | 0.141 | 0.139 | 0.161 | 0.174 | 0.186 | 0.188 | 0.193 | 0.194 |

- Training loss fell from 0.196 to about 0.07, but val loss rose after step 16. After about half an epoch, the model was overfitting the 1k training votes.
- Val accuracy never beat the untrained value. The saved best checkpoint is step 8 (T-lp below).

| Test | Run | Accuracy | Party breaks | Other votes | Nay recall | Predicted Yea |
|---|---|---|---|---|---|---|
| Balanced 2k | B-lp (untrained) | 77.7 [75.8, 79.5] | 68.4 | 87.0 | 74.7 | 1126 |
| Balanced 2k | **T-lp (trained)** | 78.2 [76.3, 80.0] | 70.8 | 85.6 | 67.7 | 1258 |
| Weighted 2k | B-lp (untrained) | 85.8 [84.2, 87.4] | 66.0 | – | 83.2 | 1169 |
| Weighted 2k | **T-lp (trained)** | 84.6 [83.0, 86.3] | 68.5 | – | 76.0 | 1276 |

McNemar test, B-lp vs T-lp: p = 0.53 on the balanced sample and p = 0.36 on the weighted sample. The changes are not significant.

Takeaways:
- Training on about 1k votes did not measurably change accuracy.
- The main effect was a shift toward Yea: train is 67% Yea, while the test samples are 57% (balanced) and 60% (weighted) Yea.
- The trained model catches about 2 points more party breaks, but misses more Nay votes.

Training curves: `results/G1-118-balanced/sft/training_curves.png` (made by `scripts/plot_training.py`).

Reports: `results/G1-118-balanced/report-balanced/report.md` and `report-weighted/report.md`.

## Run 2: LoRA SFT on G1-118-8010 (80/10/10 by date, natural vote mix) (2026-12-07)

Data: `data/G1-118-8010`, a senator-stratified sample of G1-118-serra-all with the natural mix of party breaks.

| Split | Votes | Party breaks | Dates |
|---|---|---|---|
| train | 2,800 | 204 (7.3%) | 2023-01 – 2023-06 |
| val | 350 | 23 | 2023-07 – 2023-12 |
| test | 350 | 26 | 2024 |

Model and settings:
- Instruct model with the chat template.
- LoRA r=16, alpha 32; lr 1e-4; 1 epoch; batch 32, so 87 steps.
- A val check every 20 steps on 200 val votes.

Job 390191 took 3h09m.

| Step | 0 | 20 | 40 | 60 | 80 | 87 |
|---|---|---|---|---|---|---|
| val acc | 85.5 | **92.5** | 87.0 | 88.5 | 90.0 | 90.0 |
| val loss | 0.171 | 0.090 | 0.136 | 0.088 | 0.082 | **0.082** |

- Val loss mostly keeps falling, unlike run 1.
- `best` (chosen by val accuracy) is step 20. All test numbers below use step 20.
- Figure: `results/G1-118-8010/sft/training_curves.png`.

| Test | Run | Accuracy | Party breaks | Other votes | Nay F1 | McNemar vs B-lp |
|---|---|---|---|---|---|---|
| Weighted 2k | B-lp (untrained) | 85.8 [84.2, 87.4] | 66.0 | 87.4 | 82.0 | – |
| Weighted 2k | run 1 | 84.6 [83.0, 86.3] | 68.5 | 86.0 | 79.4 | p = 0.36 |
| Weighted 2k | **run 2** | **88.1 [86.7, 89.4]** | 67.0 | 89.8 | 85.2 | **p = 0.001** |
| Balanced 2k | B-lp (untrained) | 77.7 [75.8, 79.5] | 68.4 | 87.0 | 74.4 | – |
| Balanced 2k | run 1 | 78.2 [76.3, 80.0] | 70.8 | 85.6 | 72.9 | p = 0.53 |
| Balanced 2k | **run 2** | 79.0 [77.3, 80.8] | 68.5 | 89.5 | 76.1 | p = 0.10 |
| New test (350) | B-lp (untrained) | 83.1 [79.1, 87.1] | 80.8 (n=26) | – | 78.2 | – |
| New test (350) | **run 2** | 84.9 [80.9, 88.9] | 76.9 (n=26) | – | 80.7 | p = 0.36 |

Party line is 92.6 on the weighted 2k and on the new 350-vote test.

Takeaways:
- **First significant gain from training:** +2.3 points on the realistic weighted 2k (p = 0.001). Run 2 also beats run 1 there (p = 0.0002).
- **Where the gain comes from:** other (non-break) votes, 87.4 → 89.8 on the weighted 2k. Party-break accuracy is unchanged (66–68).
- **Label bias:** training on the natural mix also removed run 1's Yea bias; Nay recall rose from 83.2 to 88.4.
- **Still below party line:** run 2 is at 88.1 against the party line's 92.6 on realistic data.
- **350-vote test:** too small for this size of gain; the confidence intervals overlap.

Reports:
- `results/G1-118-8010/report-weighted/report.md`
- `results/G1-118-8010/report-balanced/report.md`
- `results/G1-118-8010/report-test350/report.md`

## Run 3: base Llama-3.1-8B, team CLI `g1` recipe, on G1-118-8010 (2026-12-16)

Same data as run 2 (`data/G1-118-8010`: 2,800 train, 350 val, 2023), trained with `senate-train-cli` (`senate-train run <local G1-118-8010 folder> --recipe g1`, run id `G1-118-8010__g1__s0`).
- Base `meta-llama/Llama-3.1-8B`, plain-text prompt, exact log p(" Yea") vs log p(" Nay").
- LoRA r=16, alpha 32, all linear layers; lr 2e-4, warmup 5%; batch 32; up to 2 epochs.
- Val check 4 times per epoch on all 350 val votes; best step chosen by **val NLL**; early stopping after 2 checks without improvement.
- Differences from run 2: base instead of Instruct, plain prompt instead of chat template, lr 2e-4 vs 1e-4, all 350 val votes vs 200, selection by val NLL vs val accuracy.

Job 1108573 took 2h33m on an A40 and stopped early at step 110 (1.25 epochs).

| Step | 0 | 22 | 44 | 66 | 88 | 110 |
|---|---|---|---|---|---|---|
| val acc | 72.6 | 85.7 | 87.7 | **89.4** | 86.9 | 90.6 |
| val NLL | 0.509 | 0.368 | 0.405 | **0.232** | 0.360 | 0.316 |

The selected adapter (step 66) was scored with `generate_eval.py --prompt-format plain --adapter` (vLLM). On the 20 test votes the CLI also scored, all 20 predictions match the CLI's (median score difference 0.0).

| Test | Run | Accuracy | Party breaks | Nay F1 | McNemar vs run 2 | McNemar vs base B-lp |
|---|---|---|---|---|---|---|
| Weighted 2k | B-lp-base (untrained) | 75.1 [73.2, 77.0] | 59.0 | 54.4 | – | – |
| Weighted 2k | run 2 (Instruct) | 88.1 [86.7, 89.4] | 67.0 | 85.2 | – | – |
| Weighted 2k | **run 3 (base)** | 87.8 [86.3, 89.2] | 68.0 | 84.8 | p = 0.93 | p = 2e-25 |
| Balanced 2k | B-lp-base (untrained) | 68.0 [65.9, 70.0] | 59.5 | 42.8 | – | – |
| Balanced 2k | run 2 (Instruct) | 79.0 [77.3, 80.8] | 68.5 | 76.1 | – | – |
| Balanced 2k | **run 3 (base)** | 79.6 [77.9, 81.3] | 70.6 | 76.9 | p = 0.44 | p = 8e-20 |
| New test (350) | run 2 (Instruct) | 84.9 [80.9, 88.9] | 76.9 (n=26) | 80.7 | – | – |
| New test (350) | **run 3 (base)** | 86.0 [82.3, 89.4] | 84.6 (n=26) | 82.1 | p = 0.56 | – |

Takeaways:
- **Same result as run 2 from a much weaker start:** training lifts the base model by 12.7 (weighted) and 11.6 (balanced) points, to the same level as Instruct run 2 (no significant difference on any test set).
- **Beats untrained Instruct:** +2.0 on the weighted 2k (p = 0.006) and +1.9 on the balanced 2k (p = 0.02).
- **Yea bias gone:** predicted Yea 57.5% vs 60% gold (weighted), 54.8% vs 56.7% (balanced).
- **Still below party line** (87.8 vs 92.6 on the weighted 2k); party-break accuracy is 68–71, like the other runs.

Reports (all runs side by side, with McNemar for every pair):
- `results/G1-118-8010/report-base-weighted/report.md`
- `results/G1-118-8010/report-base-balanced/report.md`
- `results/G1-118-8010/report-base-test350/report.md`
