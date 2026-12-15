# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (1000 party breaks over-sampled from 2375; 1000 others from 29654), 103 senators, seed 0.

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 77.7 [75.8, 79.5] | 77.3 [75.5, 79.1] | 77.3 [75.4, 79.0] | 74.4 [72.0, 76.5] | 68.4 [65.5, 71.1] | 0.0 | – |
| **B-direct** | 77.8 [76.0, 79.6] | 77.5 [75.6, 79.2] | 77.5 [75.6, 79.2] | 74.6 [72.4, 76.7] | 68.7 [65.9, 71.6] | 0.0 | 3 |
| **B-cot** | 76.8 [74.9, 78.5] | 75.2 [73.4, 77.0] | 75.6 [73.7, 77.4] | 70.3 [67.8, 72.8] | 70.6 [67.8, 73.3] | 0.0 | 404 |
| **T-lp** | 78.2 [76.3, 80.0] | 77.0 [75.1, 78.7] | 77.3 [75.4, 79.1] | 72.9 [70.3, 75.3] | 70.8 [67.9, 73.5] | 0.0 | – |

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
| B-direct | Yea | 80.9 | 79.8 | 80.3 |
| B-direct | Nay | 74.0 | 75.3 | 74.6 |
| B-cot | Yea | 75.7 | 86.9 | 81.0 |
| B-cot | Nay | 78.8 | 63.5 | 70.3 |
| T-lp | Yea | 77.7 | 86.2 | 81.8 |
| T-lp | Nay | 79.0 | 67.7 | 72.9 |

Predicted label counts (unweighted): B-lp: {'Yea': 1126, 'Nay': 874}; B-direct: {'Yea': 1119, 'Nay': 881}; B-cot: {'Yea': 1302, 'Nay': 698}; T-lp: {'Yea': 1258, 'Nay': 742}

## By vote margin

| Condition | close (<=10) (n=651) | mid (11-40) (n=716) | lopsided (>40) (n=633) |
|---|---|---|---|
| B-lp | 85.9 | 76.1 | 71.1 |
| B-direct | 85.4 | 76.5 | 71.6 |
| B-cot | 80.6 | 78.6 | 70.8 |
| T-lp | 83.9 | 81.6 | 68.6 |

## By party

| Condition | D (n=667) | I (n=66) | R (n=1267) |
|---|---|---|---|
| B-lp | 80.2 | 77.3 | 76.4 |
| B-direct | 80.4 | 77.3 | 76.6 |
| B-cot | 81.3 | 59.1 | 75.4 |
| T-lp | 79.8 | 72.7 | 77.7 |

## Senator seen in train

| Condition | False (n=18) | True (n=1982) |
|---|---|---|
| B-lp | 72.2 | 77.7 |
| B-direct | 72.2 | 77.9 |
| B-cot | 77.8 | 76.8 |
| T-lp | 77.8 | 78.2 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 4 | 7 | 0.549 |
| B-lp vs B-cot | 186 | 168 | 0.366 |
| B-lp vs T-lp | 99 | 109 | 0.533 |
| B-direct vs B-cot | 189 | 168 | 0.29 |
| B-direct vs T-lp | 102 | 109 | 0.68 |
| B-cot vs T-lp | 163 | 191 | 0.151 |

## Sample outputs: B-cot

Mean 404 generated tokens; 1 hit the token limit.

**correct**: `s118-2-00001:L000571`, R-WY, On the Cloture Motion; gold Nay, pred Nay

> To predict Senator Cynthia M. Lummis's vote, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Senator Lummis is a Republican, which means she generally aligns with the Republican Party's stance on issues. She caucuses with Republicans, further indicating her party affiliation.
> 
> 2. **State**: Senator Lummis represents Wyoming, a state that tends to vote Republican in federal elections. This might influence her voting patterns to align with her state's conservative leanings.
> 
> 3. **Record**: Senator Lummis has a conservative voting record, as evident from her recent votes. She has voted against several nominations and bills, indicating her tendency to oppose liberal or Democratic-backed measures.
> 
> 4. **Speeches**: Senator Lummis's recent speeches have focused on issues like national defense, crypto assets, and the Congressional Review Act. Her speeches suggest that she is concerned with issues related to national security and regulatory oversight.
> 
> 5. **Earlier Votes**: Senator Lummis's recent votes have been largely consistent with her conservative record. She has voted against several nominations, including those for judges and ambassadors, and has opposed several bills, including the National Defense Authorization Act for Fiscal Year 2024.
> 
> 6. **The Measure**: The vote in question is on the Cloture Motion PN1020, which is a motion to invoke cloture on the nomination of John A. Kazen to be a U.S. District Judge for the Southern District of Texas. Cloture m […]

**wrong**: `s118-2-00003:S001191`, I-AZ, On the Cloture Motion; gold Nay, pred Yea

> To predict how Kyrsten Sinema votes, let's analyze the given information step by step:
> 
> 1. **Senator's party and caucus**: Kyrsten Sinema is an Independent who caucuses with the Democrats. This means she often aligns with Democratic views but has the freedom to vote as she sees fit.
> 
> 2. **State**: Sinema represents Arizona, a state that tends to lean Republican. However, her voting record suggests she often takes a more moderate stance.
> 
> 3. **Record**: Sinema has a record of being a key swing vote in the Senate. She has voted with both Democrats and Republicans on various occasions, often supporting bipartisan legislation.
> 
> 4. **Speeches**: In her recent floor speech, Sinema expressed her support for the Bipartisan Safer Communities Act, indicating her willingness to work across party lines.
> 
> 5. **Earlier votes**: Sinema has voted in favor of several nominations, including those for judges and other officials. This suggests she is generally supportive of the confirmation process.
> 
> 6. **The measure**: The vote in question is on the Cloture Motion PN376, which is a procedural vote to invoke cloture on the nomination of S. Kato Crews to be a U.S. District Judge for the District of Colorado. Cloture motions are often used to limit debate and move forward with a nomination.
> 
> 7. **How the vote is framed**: The cloture motion is a procedural vote, and it's likely that Sinema will vote in favor of it, as she has done in the past with similar nominations.
> 
> Considering these factors, i […]

**party break**: `s118-2-00001:S001198`, R-AK, On the Cloture Motion; gold Nay, pred Nay

> To predict how Senator Dan Sullivan votes on the Cloture Motion PN1020, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Senator Sullivan is a Republican, and as a member of the Republican Party, he generally aligns with his party's views. However, it's essential to consider his individual voting record and the specific issue at hand.
> 
> 2. **State**: Senator Sullivan represents Alaska, which might influence his voting decisions on issues related to the state or its interests. However, there is no direct connection between Alaska and the nomination of John A. Kazen to be a U.S. District Judge for the Southern District of Texas.
> 
> 3. **Record**: Senator Sullivan has a mixed voting record, but he tends to vote along party lines. He has voted against several nominations, including those for judges, as seen in his recent votes (e.g., PN981, PN904, and PN769).
> 
> 4. **Speeches**: Senator Sullivan has given speeches on various topics, including the U.S.-Russian Federation Seafood Reciprocity Act and the Workforce Housing Tax Credit Act. While these speeches provide insight into his priorities and values, they do not directly relate to the nomination of John A. Kazen.
> 
> 5. **Earlier Votes**: Senator Sullivan has voted against several nominations, including judges, as mentioned earlier. This pattern suggests that he might be inclined to vote against the Cloture Motion PN1020, which is a procedural vote to advance the nomination of John A. Kazen.
> 
> 6. **The Measure**: Th […]

