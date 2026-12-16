# Baselines: Llama-3.1-8B-Instruct (B-lp, B-direct, B-cot) and base Llama-3.1-8B (B-cot-base), no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 85.0 [82.8, 86.8] | 84.9 [82.8, 86.9] | 84.9 [82.8, 86.8] | 85.2 [83.1, 87.2] | 63.8 [53.2, 73.4] | 0.0 | – |
| **B-direct** | 85.1 [83.0, 87.0] | 85.1 [82.9, 87.1] | 85.1 [82.9, 87.0] | 85.4 [83.2, 87.4] | 63.8 [53.2, 73.4] | 0.0 | 3 |
| **B-cot** | 80.8 [78.6, 82.9] | 80.8 [78.8, 82.8] | 80.6 [78.4, 82.7] | 78.6 [75.9, 81.1] | 70.2 [60.6, 78.7] | 0.1 | 417 |
| **B-cot-base** | 59.4 [56.4, 62.2] | 59.6 [57.1, 61.7] | 56.3 [53.2, 59.1] | 44.7 [40.4, 48.4] | 70.2 [60.6, 78.7] | 0.0 | 252 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 49.7 | – | – | – |
| Always Nay | 50.3 | – | – | – |
| Party line (caucus majority) | 92.3 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 85.6 | 83.8 | 84.7 |
| B-lp | Nay | 84.3 | 86.1 | 85.2 |
| B-direct | Yea | 85.9 | 83.8 | 84.8 |
| B-direct | Nay | 84.4 | 86.4 | 85.4 |
| B-cot | Yea | 75.4 | 91.2 | 82.5 |
| B-cot | Nay | 89.0 | 70.4 | 78.6 |
| B-cot-base | Yea | 55.9 | 86.4 | 67.9 |
| B-cot-base | Nay | 70.9 | 32.7 | 44.7 |

Predicted label counts (unweighted): B-lp: {'Nay': 625, 'Yea': 591}; B-direct: {'Nay': 627, 'Yea': 589}; B-cot: {'Yea': 731, 'Nay': 484, 'None': 1}; B-cot-base: {'Yea': 934, 'Nay': 282}

## By vote margin

| Condition | close (<=10) (n=812) | mid (11-40) (n=229) | lopsided (>40) (n=175) |
|---|---|---|---|
| B-lp | 85.8 | 85.6 | 80.0 |
| B-direct | 86.0 | 86.0 | 80.0 |
| B-cot | 80.3 | 81.2 | 82.3 |
| B-cot-base | 55.9 | 64.6 | 68.6 |

## By party

| Condition | D (n=1216) |
|---|---|
| B-lp | 85.0 |
| B-direct | 85.1 |
| B-cot | 80.8 |
| B-cot-base | 59.4 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 1 | 3 | 0.625 |
| B-lp vs B-cot | 127 | 76 | 0.000422 |
| B-lp vs B-cot-base | 389 | 78 | 1.02e-50 |
| B-direct vs B-cot | 129 | 76 | 0.000262 |
| B-direct vs B-cot-base | 390 | 77 | 2.03e-51 |
| B-cot vs B-cot-base | 330 | 70 | 1.86e-41 |

## Sample outputs: B-cot

Mean 417 generated tokens; 2 hit the token limit.

**correct**: `s118-2-00001:W000805`, D-VA, On the Cloture Motion; gold Yea, pred Yea

> To predict how Senator Mark R. Warner votes, let's analyze the given information step by step:
> 
> 1. **Party and Caucus**: Senator Warner is a Democrat and caucuses with the Democratic Party. This suggests that he will generally vote in line with his party's positions.
> 
> 2. **State**: As a senator from Virginia, Warner may be influenced by the interests and opinions of his constituents. However, there is no specific information provided about Virginia's stance on this particular issue.
> 
> 3. **Record**: Warner's voting record shows that he has been voting in favor of various nominations, including those for judges and other high-ranking officials. This suggests that he may be inclined to vote in favor of John A. Kazen's nomination.
> 
> 4. **Speeches**: Warner's recent speeches have focused on issues such as national security, Ukraine, and gun safety. While these speeches do not directly address the nomination of John A. Kazen, they suggest that Warner is concerned with issues related to national security and the rule of law.
> 
> 5. **Earlier Votes**: Warner has been voting in favor of cloture motions and nominations, including those for judges and other high-ranking officials. This suggests that he may be inclined to vote in favor of John A. Kazen's nomination.
> 
> 6. **The Measure**: The cloture motion is a procedural vote that allows the Senate to move forward with a nomination. In this case, the nomination is for John A. Kazen to be a U.S. District Judge for the Southern District of Tex […]

**wrong**: `s118-2-00011:W000805`, D-VA, On the Motion; gold Nay, pred Yea

> To predict how Mark R. Warner votes, let's analyze the information given step by step.
> 
> 1. **Senator's Party and Caucus**: Mark R. Warner is a Democrat and caucuses with the Democrats. This means he generally aligns with the party's stance on most issues.
> 
> 2. **State**: Warner represents Virginia, a state that tends to lean Democratic in national elections.
> 
> 3. **Record**: Warner has a record of supporting various legislation, including some related to national security, foreign policy, and social issues. He has also been involved in the Senate Intelligence Committee, which suggests he is knowledgeable about national security and foreign policy issues.
> 
> 4. **Speeches**: Warner's recent speeches have focused on national security, foreign policy, and the importance of standing up against autocratic nation-states like Russia. He has also expressed support for Ukraine and has criticized Republican House leadership for trying to remove assistance for Ukraine.
> 
> 5. **Earlier Votes**: Warner has voted in favor of cloture on several nominations, including those related to national security and foreign policy. He has also voted in favor of the Conference Report on a defense authorization bill.
> 
> 6. **Measure in Question**: The Marshall Motion to Commit H.R. 2872 to the Committee on Appropriations with instructions is related to a bill that amends the Permanent Electronic Duck Stamp Act of 2013. While the bill's title may seem unrelated to national security or foreign policy, the fact th […]

**party break**: `s118-2-00101:W000805`, D-VA, On the Joint Resolution; gold Nay, pred Yea

> To predict how Mark R. Warner votes, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Mark R. Warner is a Democrat and caucuses with the Democrats. This suggests that he will generally vote in line with his party's positions.
> 
> 2. **State**: Warner represents Virginia, which is a swing state but has a slight lean towards the Democratic Party. However, this information alone is not enough to determine his vote.
> 
> 3. **Record**: Warner has a strong record of supporting Democratic nominees for federal judgeships, as seen in his recent votes on PN157, PN1248, PN1245, PN1241, PN675, PN738, PN1403, PN1404, and PN1406. This suggests that he will likely support the nominee for the Animal and Plant Health Inspection Service.
> 
> 4. **Speeches**: Warner has delivered speeches in support of nominees, such as Jasmine Hyejung Yoon, which suggests that he is supportive of the nomination process.
> 
> 5. **Earlier Votes**: Warner has consistently voted in favor of cloture motions and nominations for federal judgeships, which suggests that he is supportive of the nomination process.
> 
> 6. **The Measure**: The joint resolution (S.J.Res. 62) provides for congressional disapproval of a rule submitted by the Animal and Plant Health Inspection Service relating to the importation of fresh beef from Paraguay. This is a regulatory issue, and Warner's voting record suggests that he will likely support the Democratic position, which is to disapprove the rule.
> 
> 7. **Framing of the Vote**: The […]


## Sample outputs: B-cot-base

Mean 252 generated tokens; 131 hit the token limit.

**correct**: `s118-2-00001:W000805`, D-VA, On the Cloture Motion; gold Yea, pred Yea

> First, the senator's party and caucus. Warner is a Democrat who caucuses with Democrats. Second, the senator's state. Warner represents Virginia. Third, the senator's record. Warner has a 100% rating from NARAL Pro-Choice America and a 0% rating from National Right to Life Committee. Fourth, the senator's speeches. Warner has spoken in favor of abortion rights and against restrictions on abortion access. Fifth, earlier votes on similar measures. Warner has consistently voted in favor of abortion rights and against restrictions on abortion access.
> Based on these factors, it is likely that Warner will vote in favor of this measure to confirm John A. Kazen as a U.S. District Judge for the Southern District of Texas.

**wrong**: `s118-2-00007:W000805`, D-VA, On the Nomination; gold Yea, pred Nay

> First, the party and caucus. Warner is a Democrat, and the Democrats are in the majority. So he will vote with his party. Second, the state. Warner is from Virginia, which is a swing state that voted for Biden in 2020 but for Trump in 2016. So he will vote to support Biden's agenda. Third, the record. Warner has a mixed record on labor issues, but he has generally supported labor-friendly policies in the past. Fourth, speeches. Warner has not made any recent speeches on this issue, so we can't use that as a guide. Fifth, earlier votes on this measure. Warner voted against confirming McEntarfer's predecessor in 2021, so we can assume he will vote against her as well.

**party break**: `s118-2-00101:W000805`, D-VA, On the Joint Resolution; gold Nay, pred Yea

> First, what is the rule that the Senate is voting on? It's a rule about importing fresh beef from Paraguay. What does this rule do? It allows the importation of fresh beef from Paraguay. What does this mean for Virginia? It means that Virginia will be able to import more fresh beef from Paraguay, which could be beneficial for the state's economy and agriculture industry. How does Mark R. Warner usually vote on issues related to agriculture and trade? He has generally been supportive of policies that promote economic growth and job creation, including those related to agriculture and trade. In particular, he has been a strong advocate for expanding access to international markets for American farmers and businesses. Given his track record on these issues, it seems likely that he would support this rule as well.

