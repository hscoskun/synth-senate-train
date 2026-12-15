# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (1000 party breaks over-sampled from 2375; 1000 others from 29654), 103 senators, seed 0.

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 77.7 [75.8, 79.5] | 77.3 [75.5, 79.1] | 77.3 [75.4, 79.0] | 74.4 [72.0, 76.5] | 68.4 [65.5, 71.1] | 0.0 | – |
| **run1** | 78.2 [76.3, 80.0] | 77.0 [75.1, 78.7] | 77.3 [75.4, 79.1] | 72.9 [70.3, 75.3] | 70.8 [67.9, 73.5] | 0.0 | – |
| **run2** | 79.0 [77.3, 80.8] | 78.8 [77.0, 80.6] | 78.7 [76.9, 80.4] | 76.1 [73.8, 78.3] | 68.5 [65.6, 71.2] | 0.0 | – |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 56.7 | – | 59.5 | – |
| Always Nay | 43.3 | – | 40.5 | – |
| Party line (caucus majority) | 50.0 | 0.0 | 92.6 | 0.0 |
| Senator's majority vote in train | 68.2 | 58.4 | 75.5 | 58.6 |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 80.6 | 80.0 | 80.3 |
| B-lp | Nay | 74.0 | 74.7 | 74.4 |
| run1 | Yea | 77.7 | 86.2 | 81.8 |
| run1 | Nay | 79.0 | 67.7 | 72.9 |
| run2 | Yea | 82.2 | 80.3 | 81.3 |
| run2 | Nay | 75.0 | 77.3 | 76.1 |

Predicted label counts (unweighted): B-lp: {'Yea': 1126, 'Nay': 874}; run1: {'Yea': 1258, 'Nay': 742}; run2: {'Yea': 1108, 'Nay': 892}

## By vote margin

| Condition | close (<=10) (n=651) | mid (11-40) (n=716) | lopsided (>40) (n=633) |
|---|---|---|---|
| B-lp | 85.9 | 76.1 | 71.1 |
| run1 | 83.9 | 81.6 | 68.6 |
| run2 | 86.8 | 77.1 | 73.1 |

## By party

| Condition | D (n=667) | I (n=66) | R (n=1267) |
|---|---|---|---|
| B-lp | 80.2 | 77.3 | 76.4 |
| run1 | 79.8 | 72.7 | 77.7 |
| run2 | 82.3 | 72.7 | 77.6 |

## Senator seen in train

| Condition | False (n=18) | True (n=1982) |
|---|---|---|
| B-lp | 72.2 | 77.7 |
| run1 | 77.8 | 78.2 |
| run2 | 88.9 | 78.9 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs run1 | 99 | 109 | 0.533 |
| B-lp vs run2 | 101 | 127 | 0.0976 |
| run1 vs run2 | 125 | 141 | 0.358 |
