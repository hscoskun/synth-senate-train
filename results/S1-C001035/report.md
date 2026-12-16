# Baselines: Llama-3.1-8B-Instruct (B-lp, B-direct, B-cot) and base Llama-3.1-8B (B-cot-base), no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 85.0 [82.9, 86.8] | 78.1 [75.4, 81.1] | 78.5 [76.0, 81.1] | 66.7 [62.4, 70.9] | 72.7 [67.3, 77.7] | 0.0 | – |
| **B-direct** | 85.0 [82.9, 86.8] | 78.1 [75.4, 81.1] | 78.5 [76.0, 81.1] | 66.7 [62.4, 70.9] | 72.7 [67.3, 77.7] | 0.0 | 3 |
| **B-cot** | 81.6 [79.3, 83.7] | 66.8 [63.8, 69.7] | 69.2 [65.8, 72.3] | 49.7 [43.6, 54.9] | 73.7 [68.3, 79.1] | 0.0 | 432 |
| **B-cot-base** | 65.9 [63.0, 68.4] | 60.8 [57.5, 63.9] | 58.5 [55.4, 61.2] | 40.8 [36.2, 45.1] | 58.6 [52.5, 64.4] | 0.0 | 273 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 77.1 | – | – | – |
| Always Nay | 22.9 | – | – | – |
| Party line (caucus majority) | 78.2 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 89.8 | 90.8 | 90.3 |
| B-lp | Nay | 67.8 | 65.5 | 66.7 |
| B-direct | Yea | 89.8 | 90.8 | 90.3 |
| B-direct | Nay | 67.8 | 65.5 | 66.7 |
| B-cot | Yea | 84.0 | 94.1 | 88.7 |
| B-cot | Nay | 66.7 | 39.6 | 49.7 |
| B-cot-base | Yea | 82.9 | 70.3 | 76.1 |
| B-cot-base | Nay | 33.9 | 51.2 | 40.8 |

Predicted label counts (unweighted): B-lp: {'Yea': 994, 'Nay': 283}; B-direct: {'Yea': 994, 'Nay': 283}; B-cot: {'Yea': 1103, 'Nay': 174}; B-cot-base: {'Yea': 835, 'Nay': 442}

## By vote margin

| Condition | close (<=10) (n=847) | mid (11-40) (n=246) | lopsided (>40) (n=184) |
|---|---|---|---|
| B-lp | 81.8 | 91.9 | 90.2 |
| B-direct | 81.8 | 91.9 | 90.2 |
| B-cot | 78.3 | 89.4 | 86.4 |
| B-cot-base | 65.9 | 67.1 | 64.7 |

## By party

| Condition | R (n=1277) |
|---|---|
| B-lp | 85.0 |
| B-direct | 85.0 |
| B-cot | 81.6 |
| B-cot-base | 65.9 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 0 | 0 | 1 |
| B-lp vs B-cot | 107 | 64 | 0.00125 |
| B-lp vs B-cot-base | 333 | 90 | 7.28e-34 |
| B-direct vs B-cot | 107 | 64 | 0.00125 |
| B-direct vs B-cot-base | 333 | 90 | 7.28e-34 |
| B-cot vs B-cot-base | 313 | 113 | 8.33e-23 |

## Sample outputs: B-cot

Mean 432 generated tokens; 0 hit the token limit.

**correct**: `s118-2-00001:C001035`, R-ME, On the Cloture Motion; gold Yea, pred Yea

> To predict how Senator Susan M. Collins votes, let's analyze the given information step by step.
> 
> 1. **Senator's Party and Caucus**: Senator Collins is a Republican, which means she generally aligns with the Republican Party's stance on issues. However, her voting record shows that she is not a strict party-line voter.
> 
> 2. **State**: Senator Collins represents Maine, a state that tends to lean Democratic in national elections. However, this does not necessarily influence her voting behavior, as she has been a strong advocate for Maine's interests in the Senate.
> 
> 3. **Record**: Senator Collins has a mixed voting record, often voting with her party but also occasionally breaking ranks to support bipartisan legislation or opposing her party's stance on certain issues.
> 
> 4. **Speeches**: In her recent floor speeches, Senator Collins has emphasized the need for bipartisan solutions to address pressing issues, such as border security and government funding. This suggests that she is willing to work across party lines to find common ground.
> 
> 5. **Earlier Votes**: Senator Collins has voted in favor of several nominations and legislation, including the National Defense Authorization Act for Fiscal Year 2024 (H.R. 2670) and the nomination of Harry Coker, Jr. to be National Cyber Director. However, she has also voted against some legislation, such as the motion to table S.Amdt. 1373 to H.R. 2670.
> 
> 6. **The Measure**: The vote in question is on the Cloture Motion PN1020, which is a motion […]

**wrong**: `s118-2-00008:C001035`, R-ME, On the Motion to Table; gold Yea, pred Nay

> To predict how Senator Susan M. Collins votes, let's analyze the given information step by step:
> 
> 1. **Senator's Party and Caucus**: Senator Collins is a Republican, which means she generally aligns with the Republican Party's stance on issues. However, her voting record shows that she is not a strict party-line voter.
> 
> 2. **State**: Senator Collins represents Maine, a state that tends to lean Democratic in national elections. However, Maine's Republican Senator, Susan Collins, has been able to maintain her seat due to her moderate stance and ability to appeal to independent voters.
> 
> 3. **Record**: Senator Collins has a mixed voting record, often voting with her party but also occasionally breaking ranks to support Democratic legislation. She has a reputation for being a moderate and a pragmatist.
> 
> 4. **Speeches**: In her recent speeches, Senator Collins has emphasized the need for bipartisan solutions to address pressing issues, such as border security and government funding. This suggests that she is willing to work across party lines to find common ground.
> 
> 5. **Earlier Votes**: Senator Collins has voted in favor of several nominations, including those for judges and administration officials. She has also voted in favor of defense spending bills, which suggests that she supports a strong national defense.
> 
> 6. **The Measure**: The resolution in question, S.Res. 504, requests information on Israel's human rights practices. This is a sensitive issue, and Senator Collins may b […]

**party break**: `s118-2-00003:C001035`, R-ME, On the Cloture Motion; gold Yea, pred Yea

> To predict how Senator Susan M. Collins votes, let's analyze the given information step by step:
> 
> 1. **Party and Caucus**: Senator Collins is a Republican, which means she generally aligns with the Republican Party's stance on issues. She caucuses with the Republicans in the Senate.
> 
> 2. **State**: Senator Collins represents Maine, a state that tends to lean Democratic in national elections. However, this doesn't necessarily influence her voting behavior, as she is a Republican.
> 
> 3. **Record**: Senator Collins has a mixed voting record, but she tends to vote in favor of nominees for federal judgeships, as seen in her recent votes (e.g., PN1020, PN1103, PN981, PN900, PN771, PN769, PN904, and PN876). This suggests that she supports the confirmation process for judicial nominees.
> 
> 4. **Speeches**: In her recent speeches, Senator Collins has emphasized the need for bipartisan solutions to address pressing issues, such as border security (2023-12-19). She has also highlighted the importance of funding critical programs, including national defense (2023-11-29).
> 
> 5. **Earlier Votes**: Senator Collins has voted in favor of cloture motions for several judicial nominees, including PN1020, PN1103, PN981, PN900, PN771, PN769, PN904, and PN876. This suggests that she is likely to support the confirmation process for judicial nominees.
> 
> 6. **The Measure**: The vote in question is on the Cloture Motion PN376, which pertains to the confirmation of S. Kato Crews to be a U.S. District Judge for […]


## Sample outputs: B-cot-base

Mean 273 generated tokens; 165 hit the token limit.

**correct**: `s118-2-00001:C001035`, R-ME, On the Cloture Motion; gold Yea, pred Yea

> First, the senator's party and caucus. The senator is a Republican, and the caucus is Republicans. Second, the state. The senator is from Maine. Third, the record. The senator has voted with her party 93% of the time in this Congress. Fourth, speeches. The senator has not given any recent floor speeches on this issue. Fifth, earlier votes. The senator has not voted on this issue before in this Congress.
> 
> Now let's think about what the measure does and how it is framed.
> The measure is a judicial nomination to be a U.S. District Judge for the Southern District of Texas.
> The measure is framed as "Motion to Invoke Cloture: John A. Kazen to be U.S. District Judge for the Southern District of Texas".
> 
> Now let's think about what we know about Susan M. Collins.
> The senator's party and caucus are Republicans.
> The senator is from Maine.
> The senator has voted with her party 93% of the time in this Congress.
> The senator has not given any recent floor speeches on this issue.
> The senator has not voted on this issue before in this Congress.
> 
> Now let's think about what we know about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> We don't know anything about John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> Now let's think about what we know about Motion to Invoke Cloture: John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> We don't know anything about Motion to Invoke Cloture: John A. Kazen to be U.S. District Ju […]

**wrong**: `s118-2-00006:C001035`, R-ME, On the Cloture Motion; gold Yea, pred Nay

> First, the party and caucus. Collins is a Republican, and Republicans are generally against this nominee. Second, the state. Collins is from Maine, which is a blue state. Third, the record. Collins has voted against similar nominees in the past. Fourth, speeches. Collins has not made any recent speeches on this issue. Fifth, earlier votes. Collins has voted against similar nominees in the past.
> So what does that mean? It means that Susan M. Collins will vote Nay.

**party break**: `s118-2-00003:C001035`, R-ME, On the Cloture Motion; gold Yea, pred Yea

> First, the senator's party and caucus. She is a Republican, and she caucuses with the Republicans. Second, her state. She represents Maine. Third, her record. She has voted with the Republicans 93% of the time in this Congress. Fourth, her speeches on the floor of the Senate. She has spoken about border security and government funding recently on the floor of the Senate. Fifth, earlier votes on similar measures. She voted to confirm John A. Kazen to be United States District Judge for the Southern District of Texas on January 9th, 2024; she voted to confirm Sara E. Hill to be United States District Judge for the Northern District of Oklahoma on December 19th, 2023; she voted to confirm Christopher Charles Fonzone to be an Assistant Attorney General on December 19th, 2023; she voted to confirm Martin O'Malley to be Commissioner of Social Security for the remainder of the term expiring January 19, 2025 on December 18th, 2023; she voted to confirm Brandon S. Long to be United States District Judge for the Eastern District of Louisiana on December 14th, 2023; and she voted to confirm Jerry Edwards Jr., to be United States District Judge for the Western District of Louisiana on December 14th, 2023.
> 
> Now let's think about what this measure does and how it is framed.
> 
> This measure is a motion that would invoke cloture (end debate) on S.Kato Crews's nomination as a U.S.District Judge for Colorado.
> 
> The motion is sponsored by Senator John Cornyn (R-TX), who is a member of both parties […]

