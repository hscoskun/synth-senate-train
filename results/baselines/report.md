# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Data: `G1-118-serra-all` test split, seeded sample of **2000** votes (400 party breaks over-sampled from 2375; 1600 others from 29654), 103 senators, seed 0.

Metrics are **weighted** back to the full split (inverse sampling probability), in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 85.8 [84.2, 87.4] | 85.3 [83.6, 87.0] | 85.1 [83.5, 86.9] | 82.0 [79.9, 84.1] | 66.0 [61.3, 70.2] | 0.0 | – |
| **B-direct** | 85.7 [84.0, 87.2] | 85.2 [83.5, 86.8] | 85.0 [83.4, 86.6] | 81.9 [79.7, 83.9] | 65.8 [61.0, 70.2] | 0.0 | 3 |
| **B-cot** | 83.6 [82.0, 85.2] | 81.6 [79.7, 83.3] | 82.3 [80.5, 84.0] | 77.5 [74.9, 79.8] | 67.2 [62.7, 71.8] | 0.0 | 401 |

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
| B-direct | Yea | 89.0 | 87.3 | 88.1 |
| B-direct | Nay | 80.7 | 83.2 | 81.9 |
| B-cot | Yea | 83.7 | 90.9 | 87.1 |
| B-cot | Nay | 83.6 | 72.2 | 77.5 |

Predicted label counts (unweighted): B-lp: {'Yea': 1169, 'Nay': 831}; B-direct: {'Yea': 1168, 'Nay': 832}; B-cot: {'Yea': 1317, 'Nay': 683}

## By vote margin

| Condition | close (<=10) (n=870) | mid (11-40) (n=597) | lopsided (>40) (n=533) |
|---|---|---|---|
| B-lp | 88.6 | 86.3 | 79.6 |
| B-direct | 88.6 | 86.1 | 79.2 |
| B-cot | 86.3 | 80.7 | 81.7 |

## By party

| Condition | D (n=886) | I (n=64) | R (n=1050) |
|---|---|---|---|
| B-lp | 90.9 | 84.9 | 80.7 |
| B-direct | 90.7 | 84.9 | 80.6 |
| B-cot | 89.1 | 89.8 | 77.7 |

## Senator seen in train

| Condition | False (n=24) | True (n=1976) |
|---|---|---|
| B-lp | 90.1 | 85.7 |
| B-direct | 90.1 | 85.6 |
| B-cot | 85.8 | 83.6 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 7 | 4 | 0.549 |
| B-lp vs B-cot | 164 | 130 | 0.0541 |
| B-direct vs B-cot | 163 | 132 | 0.0805 |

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

