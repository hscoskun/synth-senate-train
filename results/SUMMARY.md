# Baselines: Llama-3.1-8B-Instruct, no training (2026-12-05)

No thinking = log-prob scoring (one-word generation gives practically identical answers). Thinking = chain-of-thought prompt, then "Final answer: Yea/Nay".
Party line = predict the senator's caucus majority (uses other senators' votes on the same roll call; reference only).

## G1-118 (118th Congress, all senators), test = 2024 votes

| Sample | Party line | No thinking | Thinking | Breaks: no thinking | Breaks: thinking |
|---|---|---|---|---|---|
| 2k, weighted to the full test set (`baselines/report.md`) | 92.6 | 85.8 | 83.6 | 66.0 | 67.2 |
| 2k balanced, 50% breaks, unweighted (`balanced/report.md`) | 50.0 | 77.7 | 76.8 | 68.4 | 70.6 |

## Single senators, full test set (2024-01 to 2026-11, 118th + 119th Congress)

| Senator | Votes | Break rate | Party line | No thinking | Thinking | Breaks: no thinking | Breaks: thinking |
|---|---|---|---|---|---|---|---|
| Cotton (R-AR) | 1241 | 1.4% | 98.6 | 89.1 | 85.4 | 64.7 | 64.7 |
| Barrasso (R-WY) | 1226 | 1.6% | 98.4 | 87.2 | 85.7 | 65.0 | 60.0 |
| Warner (D-VA) | 1216 | 7.7% | 92.3 | 85.0 | 80.8 | 63.8 | 70.2 |
| King (I-ME) | 1251 | 9.7% | 90.3 | 82.5 | 75.7 | 67.8 | 76.9 |
| Shaheen (D-NH) | 1218 | 10.4% | 89.6 | 82.8 | 74.9 | 70.9 | 71.7 |
| Collins (R-ME) | 1277 | 21.8% | 78.2 | **85.0** | 81.6 | 72.7 | 73.7 |

Per-run details (CIs, per-label, margin/party breakdowns, McNemar, sample CoT outputs): `results/<experiment>/report.md`.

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
