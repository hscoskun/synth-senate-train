# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (400 party breaks over-sampled from 2375; 1600 others from 29654), 103 senators, seed 0.

Metrics are **weighted** back to the full split (inverse sampling probability), in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 85.8 [84.2, 87.4] | 85.3 [83.6, 87.0] | 85.1 [83.5, 86.9] | 82.0 [79.9, 84.1] | 66.0 [61.3, 70.2] | 0.0 | – |
| **run1** | 84.6 [83.0, 86.3] | 83.1 [81.3, 85.0] | 83.6 [81.8, 85.4] | 79.4 [77.1, 81.9] | 68.5 [64.0, 73.2] | 0.0 | – |
| **run2** | 88.1 [86.7, 89.4] | 88.1 [86.7, 89.5] | 87.6 [86.2, 89.0] | 85.2 [83.4, 87.0] | 67.0 [62.3, 71.5] | 0.0 | – |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 61.0 | – | 59.5 | – |
| Always Nay | 39.0 | – | 40.5 | – |
| Party line (caucus majority) | 92.6 | 0.0 | 92.6 | 0.0 |
| Senator's majority vote in train | 77.7 | 60.2 | 75.5 | 58.6 |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 89.1 | 87.4 | 88.2 |
| B-lp | Nay | 80.9 | 83.2 | 82.0 |
| run1 | Yea | 85.5 | 90.2 | 87.8 |
| run1 | Nay | 83.2 | 76.0 | 79.4 |
| run2 | Yea | 92.2 | 87.9 | 90.0 |
| run2 | Nay | 82.3 | 88.4 | 85.2 |

Predicted label counts (unweighted): B-lp: {'Yea': 1169, 'Nay': 831}; run1: {'Yea': 1276, 'Nay': 724}; run2: {'Yea': 1137, 'Nay': 863}

## By vote margin

| Condition | close (<=10) (n=870) | mid (11-40) (n=597) | lopsided (>40) (n=533) |
|---|---|---|---|
| B-lp | 88.6 | 86.3 | 79.6 |
| run1 | 86.5 | 84.2 | 81.5 |
| run2 | 91.0 | 89.1 | 81.0 |

## By party

| Condition | D (n=886) | I (n=64) | R (n=1050) |
|---|---|---|---|
| B-lp | 90.9 | 84.9 | 80.7 |
| run1 | 90.3 | 93.4 | 78.4 |
| run2 | 92.5 | 92.1 | 83.3 |

## Senator seen in train

| Condition | False (n=24) | True (n=1976) |
|---|---|---|
| B-lp | 90.1 | 85.7 |
| run1 | 90.1 | 84.6 |
| run2 | 90.1 | 88.0 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs run1 | 93 | 80 | 0.362 |
| B-lp vs run2 | 62 | 104 | 0.00139 |
| run1 vs run2 | 81 | 136 | 0.00023 |
