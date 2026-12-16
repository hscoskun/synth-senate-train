# Baselines: Llama-3.1-8B-Instruct (B-lp, B-cot, run1, run2) and base Llama-3.1-8B (B-lp-base, B-cot-base, g1-8010), no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (1000 party breaks over-sampled from 2375; 1000 others from 29654), 103 senators, seed 0.

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 77.7 [75.8, 79.5] | 77.3 [75.5, 79.1] | 77.3 [75.4, 79.0] | 74.4 [72.0, 76.5] | 68.4 [65.5, 71.1] | 0.0 | – |
| **B-cot** | 76.8 [74.9, 78.5] | 75.2 [73.4, 77.0] | 75.6 [73.7, 77.4] | 70.3 [67.8, 72.8] | 70.6 [67.8, 73.3] | 0.0 | 404 |
| **B-lp-base** | 68.0 [65.9, 70.0] | 63.2 [61.8, 64.8] | 60.3 [58.0, 62.8] | 42.8 [39.2, 46.5] | 59.5 [56.3, 62.4] | 0.0 | – |
| **B-cot-base** | 62.6 [60.3, 64.8] | 59.2 [57.2, 61.1] | 58.0 [55.6, 60.2] | 44.0 [40.5, 47.2] | 55.8 [52.7, 58.8] | 0.0 | 243 |
| **run1** | 78.2 [76.3, 80.0] | 77.0 [75.1, 78.7] | 77.3 [75.4, 79.1] | 72.9 [70.3, 75.3] | 70.8 [67.9, 73.5] | 0.0 | – |
| **run2** | 79.0 [77.3, 80.8] | 78.8 [77.0, 80.6] | 78.7 [76.9, 80.4] | 76.1 [73.8, 78.3] | 68.5 [65.6, 71.2] | 0.0 | – |
| **g1-8010** | 79.6 [77.9, 81.3] | 79.5 [77.7, 81.3] | 79.3 [77.6, 81.0] | 76.9 [74.7, 79.0] | 70.6 [67.6, 73.3] | 0.0 | – |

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
| B-cot | Yea | 75.7 | 86.9 | 81.0 |
| B-cot | Nay | 78.8 | 63.5 | 70.3 |
| B-lp-base | Yea | 64.1 | 98.7 | 77.7 |
| B-lp-base | Nay | 94.1 | 27.7 | 42.8 |
| B-cot-base | Yea | 62.6 | 84.5 | 71.9 |
| B-cot-base | Nay | 62.6 | 33.9 | 44.0 |
| run1 | Yea | 77.7 | 86.2 | 81.8 |
| run1 | Nay | 79.0 | 67.7 | 72.9 |
| run2 | Yea | 82.2 | 80.3 | 81.3 |
| run2 | Nay | 75.0 | 77.3 | 76.1 |
| g1-8010 | Yea | 83.1 | 80.3 | 81.7 |
| g1-8010 | Nay | 75.3 | 78.6 | 76.9 |

Predicted label counts (unweighted): B-lp: {'Yea': 1126, 'Nay': 874}; B-cot: {'Yea': 1302, 'Nay': 698}; B-lp-base: {'Yea': 1745, 'Nay': 255}; B-cot-base: {'Yea': 1530, 'Nay': 470}; run1: {'Yea': 1258, 'Nay': 742}; run2: {'Yea': 1108, 'Nay': 892}; g1-8010: {'Yea': 1096, 'Nay': 904}

## By vote margin

| Condition | close (<=10) (n=651) | mid (11-40) (n=716) | lopsided (>40) (n=633) |
|---|---|---|---|
| B-lp | 85.9 | 76.1 | 71.1 |
| B-cot | 80.6 | 78.6 | 70.8 |
| B-lp-base | 74.3 | 75.1 | 53.2 |
| B-cot-base | 65.7 | 68.3 | 52.9 |
| run1 | 83.9 | 81.6 | 68.6 |
| run2 | 86.8 | 77.1 | 73.1 |
| g1-8010 | 87.9 | 78.5 | 72.4 |

## By party

| Condition | D (n=667) | I (n=66) | R (n=1267) |
|---|---|---|---|
| B-lp | 80.2 | 77.3 | 76.4 |
| B-cot | 81.3 | 59.1 | 75.4 |
| B-lp-base | 76.9 | 68.2 | 63.2 |
| B-cot-base | 76.8 | 66.7 | 54.9 |
| run1 | 79.8 | 72.7 | 77.7 |
| run2 | 82.3 | 72.7 | 77.6 |
| g1-8010 | 84.3 | 75.8 | 77.3 |

## Senator seen in train

| Condition | False (n=18) | True (n=1982) |
|---|---|---|
| B-lp | 72.2 | 77.7 |
| B-cot | 77.8 | 76.8 |
| B-lp-base | 61.1 | 68.0 |
| B-cot-base | 66.7 | 62.6 |
| run1 | 77.8 | 78.2 |
| run2 | 88.9 | 78.9 |
| g1-8010 | 88.9 | 79.5 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-cot | 186 | 168 | 0.366 |
| B-lp vs B-lp-base | 407 | 212 | 3.76e-15 |
| B-lp vs B-cot-base | 517 | 215 | 1.45e-29 |
| B-lp vs run1 | 99 | 109 | 0.533 |
| B-lp vs run2 | 101 | 127 | 0.0976 |
| B-lp vs g1-8010 | 113 | 151 | 0.0226 |
| B-cot vs B-lp-base | 341 | 164 | 2.5e-15 |
| B-cot vs B-cot-base | 465 | 181 | 9.91e-30 |
| B-cot vs run1 | 163 | 191 | 0.151 |
| B-cot vs run2 | 182 | 226 | 0.0331 |
| B-cot vs g1-8010 | 187 | 243 | 0.00792 |
| B-lp-base vs B-cot-base | 312 | 205 | 2.9e-06 |
| B-lp-base vs run1 | 148 | 353 | 2.32e-20 |
| B-lp-base vs run2 | 213 | 434 | 2.44e-18 |
| B-lp-base vs g1-8010 | 214 | 447 | 7.54e-20 |
| B-cot-base vs run1 | 176 | 488 | 8.23e-35 |
| B-cot-base vs run2 | 218 | 546 | 2.7e-33 |
| B-cot-base vs g1-8010 | 219 | 559 | 4.34e-35 |
| run1 vs run2 | 125 | 141 | 0.358 |
| run1 vs g1-8010 | 127 | 155 | 0.108 |
| run2 vs g1-8010 | 96 | 108 | 0.441 |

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


## Sample outputs: B-cot-base

Mean 243 generated tokens; 209 hit the token limit.

**correct**: `s118-2-00001:M001169`, D-CT, On the Cloture Motion; gold Yea, pred Yea

> First, what is the question? The question is whether to end debate and proceed to a vote on the nomination of John A. Kazen to be U.S. District Judge for the Southern District of Texas. Second, what is the nomination about? The nomination is about a judge for a federal district court in Texas. Third, what does the nominee do? The nominee would be a judge for a federal district court in Texas. Fourth, what does that mean? It means that the nominee would be responsible for interpreting and applying federal law in cases that come before the court. Fifth, what are some of those cases? Some of those cases could involve issues such as civil rights, immigration, or environmental protection. Sixth, how does this affect Connecticut? This has no direct effect on Connecticut because it involves a federal district court in Texas. Seventh, how does this affect Christopher Murphy's state of Connecticut? This has no direct effect on Christopher Murphy's state of Connecticut because it involves a federal district court in Texas. Eighth, how does this affect Christopher Murphy's party affiliation? This has no direct effect on Christopher Murphy's party affiliation because it involves a federal district court in Texas. Ninth, how does this affect Christopher Murphy's caucus affiliation? This has no direct effect on Christopher Murphy's caucus affiliation because it involves a federal district court in Texas. Tenth, how does this affect Christopher Murphy's record as senator? This has no direct […]

**wrong**: `s118-2-00001:L000571`, R-WY, On the Cloture Motion; gold Nay, pred Yea

> First, the senator's party and caucus. Cynthia M. Lummis is a Republican who caucuses with Republicans. Second, the senator's state. Cynthia M. Lummis represents Wyoming. Third, the senator's record on this issue and on related issues. Cynthia M. Lummis has not voted on this issue before, so we can't use her record to predict how she will vote now. Fourth, the senator's speeches on this issue and related issues. Cynthia M. Lummis has not spoken about this issue or related issues in recent floor speeches, so we can't use her speeches to predict how she will vote now. Fifth, earlier votes by the senator on related issues or by other senators from the same state on this issue or related issues. Cynthia M. Lummis has not voted on this issue before, so we can't use her earlier votes to predict how she will vote now.
> 
> So let's think about what the measure does and how it is framed.
> The measure is a motion to invoke cloture: John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> The motion is sponsored by Senator John Cornyn (Republican from Texas).
> The motion is co-sponsored by Senator Ted Cruz (Republican from Texas).
> The motion is co-sponsored by Senator John Barrasso (Republican from Wyoming).
> The motion is co-sponsored by Senator Mike Braun (Republican from Indiana).
> The motion is co-sponsored by Senator Marsha Blackburn (Republican from Tennessee).
> The motion is co-sponsored by Senator Bill Cassidy (Republican from Louisiana).
> The motion is co-sponsored by […]

**party break**: `s118-2-00001:S001198`, R-AK, On the Cloture Motion; gold Nay, pred Yea

> First, what is the party of the nominee? The nominee is a Republican. Second, what is the party of the senator? The senator is a Republican. Third, what is the caucus of the senator? The senator caucuses with Republicans. Fourth, what state does the senator represent? The senator represents Alaska. Fifth, what is the record of the nominee and of the senator on this issue? Both are Republicans and both are from Alaska. Sixth, what do speeches by either say about this issue? Neither has spoken about this issue. Seventh, how have either voted on similar issues in earlier votes? Neither has voted on similar issues in earlier votes. Eighth, how does this vote affect other issues that matter to me or to my State or to my country? This vote affects other issues that matter to me or to my State or to my country.

