# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Data: `G1-118-serra-all` test split, seeded sample of **350** votes (26 party breaks over-sampled from 2375; 324 others from 29654), 101 senators, seed 0.

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 83.1 [79.1, 87.1] | 82.6 [78.3, 86.6] | 82.2 [77.9, 86.2] | 78.2 [72.5, 83.2] | 80.8 [65.4, 96.2] | 0.0 | – |
| **T-lp** | 84.9 [80.9, 88.9] | 84.7 [80.3, 88.7] | 84.1 [79.7, 88.1] | 80.7 [75.2, 85.6] | 76.9 [57.7, 92.3] | 0.0 | – |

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
| T-lp | Yea | 89.9 | 85.3 | 87.5 |
| T-lp | Nay | 77.6 | 84.1 | 80.7 |

Predicted label counts (unweighted): B-lp: {'Yea': 211, 'Nay': 139}; T-lp: {'Yea': 207, 'Nay': 143}

## By vote margin

| Condition | close (<=10) (n=147) | mid (11-40) (n=102) | lopsided (>40) (n=101) |
|---|---|---|---|
| B-lp | 87.1 | 85.3 | 75.2 |
| T-lp | 87.1 | 91.2 | 75.2 |

## By party

| Condition | D (n=169) | I (n=13) | R (n=168) |
|---|---|---|---|
| B-lp | 88.2 | 69.2 | 79.2 |
| T-lp | 91.1 | 76.9 | 79.2 |

## Senator seen in train

| Condition | False (n=4) | True (n=346) |
|---|---|---|
| B-lp | 50.0 | 83.5 |
| T-lp | 75.0 | 85.0 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs T-lp | 12 | 18 | 0.362 |
