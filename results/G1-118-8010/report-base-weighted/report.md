# Baselines: Llama-3.1-8B-Instruct (B-lp, B-cot, run1, run2) and base Llama-3.1-8B (B-lp-base, B-cot-base, g1-8010), no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (400 party breaks over-sampled from 2375; 1600 others from 29654), 103 senators, seed 0.

Metrics are **weighted** back to the full split (inverse sampling probability), in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 85.8 [84.2, 87.4] | 85.3 [83.6, 87.0] | 85.1 [83.5, 86.9] | 82.0 [79.9, 84.1] | 66.0 [61.3, 70.2] | 0.0 | – |
| **B-cot** | 83.6 [82.0, 85.2] | 81.6 [79.7, 83.3] | 82.3 [80.5, 84.0] | 77.5 [74.9, 79.8] | 67.2 [62.7, 71.8] | 0.0 | 401 |
| **B-lp-base** | 75.1 [73.2, 77.0] | 68.4 [66.6, 70.2] | 68.7 [66.2, 70.9] | 54.4 [50.6, 58.0] | 59.0 [54.0, 63.7] | 0.0 | – |
| **B-cot-base** | 68.4 [66.1, 70.6] | 62.7 [60.6, 64.7] | 62.6 [59.9, 64.9] | 47.8 [43.9, 51.3] | 58.8 [54.0, 63.7] | 0.0 | 248 |
| **run1** | 84.6 [83.0, 86.3] | 83.1 [81.3, 85.0] | 83.6 [81.8, 85.4] | 79.4 [77.1, 81.9] | 68.5 [64.0, 73.2] | 0.0 | – |
| **run2** | 88.1 [86.7, 89.4] | 88.1 [86.7, 89.5] | 87.6 [86.2, 89.0] | 85.2 [83.4, 87.0] | 67.0 [62.3, 71.5] | 0.0 | – |
| **g1-8010** | 87.8 [86.3, 89.2] | 87.8 [86.3, 89.2] | 87.3 [85.8, 88.7] | 84.8 [82.9, 86.6] | 68.0 [63.2, 72.5] | 0.0 | – |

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
| B-cot | Yea | 83.7 | 90.9 | 87.1 |
| B-cot | Nay | 83.6 | 72.2 | 77.5 |
| B-lp-base | Yea | 71.4 | 98.9 | 82.9 |
| B-lp-base | Nay | 95.6 | 38.0 | 54.4 |
| B-cot-base | Yea | 68.7 | 88.3 | 77.3 |
| B-cot-base | Nay | 67.0 | 37.2 | 47.8 |
| run1 | Yea | 85.5 | 90.2 | 87.8 |
| run1 | Nay | 83.2 | 76.0 | 79.4 |
| run2 | Yea | 92.2 | 87.9 | 90.0 |
| run2 | Nay | 82.3 | 88.4 | 85.2 |
| g1-8010 | Yea | 91.8 | 87.9 | 89.8 |
| g1-8010 | Nay | 82.2 | 87.7 | 84.8 |

Predicted label counts (unweighted): B-lp: {'Yea': 1169, 'Nay': 831}; B-cot: {'Yea': 1317, 'Nay': 683}; B-lp-base: {'Yea': 1700, 'Nay': 300}; B-cot-base: {'Yea': 1554, 'Nay': 446}; run1: {'Yea': 1276, 'Nay': 724}; run2: {'Yea': 1137, 'Nay': 863}; g1-8010: {'Yea': 1149, 'Nay': 851}

## By vote margin

| Condition | close (<=10) (n=870) | mid (11-40) (n=597) | lopsided (>40) (n=533) |
|---|---|---|---|
| B-lp | 88.6 | 86.3 | 79.6 |
| B-cot | 86.3 | 80.7 | 81.7 |
| B-lp-base | 73.4 | 72.7 | 81.5 |
| B-cot-base | 64.1 | 67.1 | 78.2 |
| run1 | 86.5 | 84.2 | 81.5 |
| run2 | 91.0 | 89.1 | 81.0 |
| g1-8010 | 91.1 | 89.5 | 79.3 |

## By party

| Condition | D (n=886) | I (n=64) | R (n=1050) |
|---|---|---|---|
| B-lp | 90.9 | 84.9 | 80.7 |
| B-cot | 89.1 | 89.8 | 77.7 |
| B-lp-base | 86.2 | 87.4 | 63.1 |
| B-cot-base | 86.9 | 72.7 | 49.2 |
| run1 | 90.3 | 93.4 | 78.4 |
| run2 | 92.5 | 92.1 | 83.3 |
| g1-8010 | 93.0 | 92.7 | 82.2 |

## Senator seen in train

| Condition | False (n=24) | True (n=1976) |
|---|---|---|
| B-lp | 90.1 | 85.7 |
| B-cot | 85.8 | 83.6 |
| B-lp-base | 81.5 | 75.1 |
| B-cot-base | 77.2 | 68.2 |
| run1 | 90.1 | 84.6 |
| run2 | 90.1 | 88.0 |
| g1-8010 | 90.1 | 87.8 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-cot | 164 | 130 | 0.0541 |
| B-lp vs B-lp-base | 370 | 167 | 1.1e-18 |
| B-lp vs B-cot-base | 495 | 174 | 1.48e-36 |
| B-lp vs run1 | 93 | 80 | 0.362 |
| B-lp vs run2 | 62 | 104 | 0.00139 |
| B-lp vs g1-8010 | 80 | 120 | 0.00569 |
| B-cot vs B-lp-base | 302 | 133 | 3.37e-16 |
| B-cot vs B-cot-base | 455 | 168 | 1.71e-31 |
| B-cot vs run1 | 145 | 166 | 0.257 |
| B-cot vs run2 | 124 | 200 | 2.86e-05 |
| B-cot vs g1-8010 | 128 | 202 | 5.48e-05 |
| B-lp-base vs B-cot-base | 303 | 185 | 1.03e-07 |
| B-lp-base vs run1 | 125 | 315 | 5.33e-20 |
| B-lp-base vs run2 | 164 | 409 | 3.9e-25 |
| B-lp-base vs g1-8010 | 158 | 401 | 2.34e-25 |
| B-cot-base vs run1 | 165 | 473 | 2.33e-35 |
| B-cot-base vs run2 | 168 | 531 | 1.01e-44 |
| B-cot-base vs g1-8010 | 166 | 527 | 1.25e-44 |
| run1 vs run2 | 81 | 136 | 0.00023 |
| run1 vs g1-8010 | 94 | 147 | 0.000775 |
| run2 vs g1-8010 | 68 | 66 | 0.931 |

## Sample outputs: B-cot

Mean 401 generated tokens; 0 hit the token limit.

**correct**: `s118-2-00001:B001288`, D-NJ, On the Cloture Motion; gold Yea, pred Yea

> To predict Cory A. Booker's vote, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Cory A. Booker is a Democrat and caucuses with the Democrats. This suggests that he will generally vote in line with his party's positions.
> 
> 2. **State**: Booker represents New Jersey, which is a Democratic-leaning state. This may influence his voting decisions, but it's not a strong indicator in this case.
> 
> 3. **Record**: Booker has a progressive voting record, supporting issues like women's rights, affirmative action, same-sex marriage, and single-payer healthcare. He has also pushed for economic reforms to address wealth inequality and has pursued measures to reform the criminal justice system.
> 
> 4. **Recent Speeches**: In his recent speeches, Booker has shown a willingness to work across the aisle and has expressed enthusiasm for bipartisan efforts. However, he has also been vocal about his concerns regarding gun violence and has advocated for commonsense steps to address the issue.
> 
> 5. **Recent Votes**: Booker has voted in favor of several nominations, including those for judges and other officials. He has also voted against the National Defense Authorization Act for Fiscal Year 2024, which may indicate that he is willing to take a stand on issues that he feels strongly about.
> 
> 6. **Vote to Predict**: The question is on the Cloture Motion PN1020, which is a vote to invoke cloture on the nomination of John A. Kazen to be a U.S. District Judge for the Southern District of […]

**wrong**: `s118-2-00001:M001198`, R-KS, On the Cloture Motion; gold Nay, pred Yea

> To predict how Senator Roger Marshall votes, let's analyze the given information step by step:
> 
> 1. **Party and Caucus**: Roger Marshall is a Republican senator, which means he generally aligns with the Republican Party's stance on issues. He caucuses with the Republicans, further indicating his party affiliation.
> 
> 2. **State**: Marshall represents Kansas, a state that tends to vote Republican in federal elections. This might influence his voting decisions, as he may be more likely to support policies that benefit his constituents and the state.
> 
> 3. **Record**: Marshall's voting record in the Senate is not explicitly provided, but we can infer his stance on certain issues from his recent speeches and votes. He has shown support for agricultural interests, as evident from his speeches on the Whole Milk for Healthy Kids Act and his recognition of the Mid Kansas Cooperative.
> 
> 4. **Speeches**: Marshall's speeches often highlight his connection to Kansas and its agricultural industry. He has expressed his appreciation for dairy farmers and the importance of whole milk in maintaining the health and strength of growing kids and adults. This suggests that he may be more likely to support policies that benefit the agricultural sector.
> 
> 5. **Earlier Votes**: Marshall's recent votes provide some insight into his voting behavior. He has voted in favor of the National Defense Authorization Act for Fiscal Year 2024 (H.R. 2670), which indicates his support for military spending and defense-r […]

**party break**: `s118-2-00002:H001089`, R-MO, On the Nomination; gold Nay, pred Nay

> To predict Josh Hawley's vote, let's analyze the information step by step:
> 
> 1. **Senator's Party and Caucus**: Josh Hawley is a Republican senator, which means he generally aligns with the Republican Party's stance on issues. He caucuses with the Republicans, further solidifying his party affiliation.
> 
> 2. **State**: Hawley represents Missouri, a state that tends to vote Republican in federal elections. This might influence his voting behavior, as he may be more likely to align with the views of his constituents.
> 
> 3. **Record**: Hawley's voting record shows that he has been consistent in his opposition to certain nominations and bills, particularly those related to national defense and judicial appointments. He has also been critical of big tech companies, as evident from his recent floor speeches.
> 
> 4. **Speeches**: Hawley's recent floor speeches highlight his concerns about big tech companies and their potential impact on society. He has expressed a desire to hold these companies accountable for their actions, which might suggest that he would support a nomination that aligns with this goal.
> 
> 5. **Earlier Votes**: Hawley's earlier votes on this measure (PN1020) are not available in the provided information. However, we can look at his recent votes on similar nominations. He has consistently voted against nominations, particularly those related to national defense and judicial appointments.
> 
> 6. **Measure**: The measure in question is the confirmation of John A. Kazen, of Texas […]


## Sample outputs: B-cot-base

Mean 248 generated tokens; 197 hit the token limit.

**correct**: `s118-2-00001:B001288`, D-NJ, On the Cloture Motion; gold Yea, pred Yea

> First, the senator's party and caucus. Cory A. Booker is a Democrat who caucuses with the Democrats. Second, the senator's state. Cory A. Booker represents New Jersey. Third, the senator's record on this issue. Cory A. Booker has a 100% rating from the Brady Campaign to Prevent Gun Violence and a 0% rating from the National Rifle Association of America Political Victory Fund, so he is very likely to vote Yea on this issue. Fourth, speeches by the senator on this issue. Cory A. Booker has not given any recent speeches on this issue that are relevant to this vote, so we can't use that information here. Fifth, earlier votes by the senator on this issue or similar issues in Congress or in his state legislature or other political office (if any). Cory A. Booker has voted Yea on similar issues in Congress and in his state legislature or other political office (if any), so he is very likely to vote Yea on this issue again here.
> 
> So let's think about what the measure does and how it is framed.
> 
> The measure is about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The measure is about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The measure is about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The measure is about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The measure is about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The meas […]

**wrong**: `s118-2-00001:M001198`, R-KS, On the Cloture Motion; gold Nay, pred Yea

> First, the party and caucus. Marshall is a Republican, and Republicans are more likely to vote Yea than Nay. Second, the state. Marshall is from Kansas, which is a Republican-leaning state. Third, the record. Marshall has a conservative voting record, which suggests he would vote Yea on this motion. Fourth, speeches. Marshall has not given any recent speeches on this topic, so we can't use that information to predict his vote. Fifth, earlier votes. Marshall has voted in line with his party on most previous votes, so we can assume he will vote Yea on this motion as well.

**party break**: `s118-2-00002:H001089`, R-MO, On the Nomination; gold Nay, pred Nay

> First, the nominee is a Republican. Second, the nominee is from Texas. Third, the nominee is a judge. Fourth, the nominee is for a district court. Fifth, the nominee is for a district court in Texas. Sixth, the nominee is for a district court in Texas that covers Houston and its suburbs. Seventh, the nominee has been nominated by President Biden. Eighth, President Biden has nominated many judges to district courts in Texas that cover Houston and its suburbs. Ninth, President Biden has nominated many judges to district courts in Texas that cover Houston and its suburbs who are Democrats or independents who caucus with Democrats. Tenth, President Biden has nominated many judges to district courts in Texas that cover Houston and its suburbs who are Democrats or independents who caucus with Democrats who are women or people of color.
> 
> So what do we know? We know that Josh Hawley will vote Nay on this nomination.

