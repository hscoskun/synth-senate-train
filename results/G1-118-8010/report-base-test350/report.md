# Baselines: Llama-3.1-8B-Instruct (B-lp, B-cot, run1, run2) and base Llama-3.1-8B (B-lp-base, B-cot-base, g1-8010), no training

Data: `G1-118-serra-all` test split, seeded sample of **350** votes (26 party breaks over-sampled from 2375; 324 others from 29654), 101 senators, seed 0.

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 83.1 [79.1, 87.1] | 82.6 [78.3, 86.6] | 82.2 [77.9, 86.2] | 78.2 [72.5, 83.2] | 80.8 [65.4, 96.2] | 0.0 | – |
| **run2** | 84.9 [80.9, 88.9] | 84.7 [80.3, 88.7] | 84.1 [79.7, 88.1] | 80.7 [75.2, 85.6] | 76.9 [57.7, 92.3] | 0.0 | – |
| **g1-8010** | 86.0 [82.3, 89.4] | 85.8 [81.8, 89.5] | 85.3 [81.2, 88.9] | 82.1 [76.6, 86.7] | 84.6 [69.2, 96.2] | 0.0 | – |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 62.3 | – | 59.5 | – |
| Always Nay | 37.7 | – | 40.5 | – |
| Party line (caucus majority) | 92.6 | 0.0 | 92.6 | 0.0 |
| Senator's majority vote in train | 72.8 | 65.4 | 75.5 | 58.6 |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 87.7 | 84.9 | 86.2 |
| B-lp | Nay | 76.3 | 80.3 | 78.2 |
| run2 | Yea | 89.9 | 85.3 | 87.5 |
| run2 | Nay | 77.6 | 84.1 | 80.7 |
| g1-8010 | Yea | 90.4 | 86.7 | 88.5 |
| g1-8010 | Nay | 79.4 | 84.8 | 82.1 |

Predicted label counts (unweighted): B-lp: {'Yea': 211, 'Nay': 139}; run2: {'Yea': 207, 'Nay': 143}; g1-8010: {'Yea': 209, 'Nay': 141}

## By vote margin

| Condition | close (<=10) (n=147) | mid (11-40) (n=102) | lopsided (>40) (n=101) |
|---|---|---|---|
| B-lp | 87.1 | 85.3 | 75.2 |
| run2 | 87.1 | 91.2 | 75.2 |
| g1-8010 | 89.1 | 90.2 | 77.2 |

## By party

| Condition | D (n=169) | I (n=13) | R (n=168) |
|---|---|---|---|
| B-lp | 88.2 | 69.2 | 79.2 |
| run2 | 91.1 | 76.9 | 79.2 |
| g1-8010 | 92.9 | 76.9 | 79.8 |

## Senator seen in train

| Condition | False (n=4) | True (n=346) |
|---|---|---|
| B-lp | 50.0 | 83.5 |
| run2 | 75.0 | 85.0 |
| g1-8010 | 75.0 | 86.1 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs run2 | 12 | 18 | 0.362 |
| B-lp vs g1-8010 | 10 | 20 | 0.0987 |
| run2 vs g1-8010 | 11 | 15 | 0.557 |
