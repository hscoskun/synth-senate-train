# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 89.1 [87.3, 90.9] | 89.2 [87.3, 90.9] | 88.5 [86.6, 90.4] | 85.9 [83.5, 88.2] | 64.7 [41.2, 88.2] | 0.0 | – |
| **B-direct** | 89.1 [87.3, 90.9] | 89.2 [87.3, 90.9] | 88.5 [86.6, 90.4] | 85.9 [83.5, 88.2] | 64.7 [41.2, 88.2] | 0.0 | 3 |
| **B-cot** | 85.4 [83.2, 87.3] | 82.8 [80.5, 85.0] | 83.8 [81.4, 85.9] | 78.7 [75.6, 81.5] | 64.7 [41.2, 88.2] | 0.0 | 407 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 63.0 | – | – | – |
| Always Nay | 37.0 | – | – | – |
| Party line (caucus majority) | 98.6 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 93.4 | 89.0 | 91.2 |
| B-lp | Nay | 82.7 | 89.3 | 85.9 |
| B-direct | Yea | 93.4 | 89.0 | 91.2 |
| B-direct | Nay | 82.7 | 89.3 | 85.9 |
| B-cot | Yea | 85.3 | 92.8 | 88.9 |
| B-cot | Nay | 85.6 | 72.8 | 78.7 |

Predicted label counts (unweighted): B-lp: {'Yea': 745, 'Nay': 496}; B-direct: {'Yea': 745, 'Nay': 496}; B-cot: {'Yea': 851, 'Nay': 390}

## By vote margin

| Condition | close (<=10) (n=835) | mid (11-40) (n=232) | lopsided (>40) (n=174) |
|---|---|---|---|
| B-lp | 91.3 | 90.5 | 77.0 |
| B-direct | 91.3 | 90.5 | 77.0 |
| B-cot | 86.5 | 89.7 | 74.7 |

## By party

| Condition | R (n=1241) |
|---|---|
| B-lp | 89.1 |
| B-direct | 89.1 |
| B-cot | 85.4 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 0 | 0 | 1 |
| B-lp vs B-cot | 97 | 51 | 0.000194 |
| B-direct vs B-cot | 97 | 51 | 0.000194 |

## Sample outputs: B-cot

Mean 407 generated tokens; 0 hit the token limit.

**correct**: `s118-2-00003:C001095`, R-AR, On the Cloture Motion; gold Nay, pred Nay

> To predict how Senator Tom Cotton votes, let's analyze the given information step by step:
> 
> 1. **Senator's Party and Caucus**: Tom Cotton is a Republican, which means he generally aligns with the Republican Party's stance on most issues.
> 
> 2. **State**: As a senator from Arkansas, Cotton may be influenced by the state's conservative leanings. However, this factor alone is not decisive in predicting his vote.
> 
> 3. **Record**: Cotton's voting record shows a strong conservative stance, with a focus on national security, defense, and law enforcement. He has voted against many of President Biden's nominees, particularly those related to the Department of Justice and the Department of Defense.
> 
> 4. **Speeches**: Cotton's recent speeches have highlighted his concerns about national security, particularly with regards to Iran and its proxies. He has also expressed support for the military and defense spending.
> 
> 5. **Earlier Votes**: Cotton's recent votes have been largely consistent with his conservative record, with a focus on national security and defense. He has voted against many of President Biden's nominees, particularly those related to the Department of Justice and the Department of Defense.
> 
> 6. **The Measure**: The vote in question is on the Cloture Motion PN376, which is to confirm S. Kato Crews to be a U.S. District Judge for the District of Colorado. While this is a judicial nomination, Cotton's voting record suggests that he may be skeptical of certain nominees, particularl […]

**wrong**: `s118-2-00002:C001095`, R-AR, On the Nomination; gold Yea, pred Nay

> To predict how Senator Tom Cotton votes, let's analyze the given information step by step.
> 
> 1. **Senator's Party and Caucus**: Tom Cotton is a Republican and caucuses with the Republicans. This suggests that he will generally vote in line with the Republican Party's stance on most issues.
> 
> 2. **State**: As a senator from Arkansas, Cotton may be influenced by the state's conservative leanings. However, this factor alone is not enough to determine his vote, as his party affiliation and caucus are more significant.
> 
> 3. **Record**: Cotton's voting record shows that he has been consistently conservative, voting against many of the Biden administration's nominees and policies. This suggests that he will likely vote against the nominee in question, John A. Kazen, if he has any reservations about Kazen's qualifications or the administration's choice.
> 
> 4. **Speeches**: Cotton's recent speeches have focused on issues like national security, Iran, and terrorism. While these speeches do not directly address the nomination of John A. Kazen, they suggest that Cotton is concerned about the administration's handling of national security issues. This concern may lead him to scrutinize the nominee's qualifications and voting record.
> 
> 5. **Earlier Votes**: Cotton's recent votes have been largely conservative, with him voting against many of the Biden administration's nominees. This pattern suggests that he will likely vote against the nomination of John A. Kazen, unless there are compelling rea […]

**party break**: `s118-2-00068:C001095`, R-AR, On the Cloture Motion; gold Yea, pred Yea

> To predict how Senator Tom Cotton votes, let's analyze the information given step by step.
> 
> 1. **Senator's Party and Caucus**: Tom Cotton is a Republican, which means he generally aligns with the Republican Party's stance on issues. He caucuses with the Republicans in the Senate.
> 
> 2. **State**: Cotton represents Arkansas, a state that tends to vote Republican in federal elections.
> 
> 3. **Record**: Based on the recent floor speeches, it appears that Cotton is a strong critic of President Biden's policies, particularly on issues related to national security, foreign policy, and border control. He has also shown support for law enforcement and veterans.
> 
> 4. **Speeches**: Cotton's recent speeches have been critical of President Biden's handling of foreign policy, particularly with regards to Russia, Iran, and China. He has also expressed support for Ukraine and has been critical of the Biden administration's policies on immigration.
> 
> 5. **Earlier Votes**: Cotton has voted in line with his party on several recent votes, including supporting a bill to make further continuing appropriations for fiscal year 2024 and overriding a veto on a joint resolution related to the Federal Highway Administration.
> 
> 6. **Vote to Predict**: The question is on the Cloture Motion PN1213, which is a motion to invoke cloture on the nomination of Ronald T. Keohane to be an Assistant Secretary of Defense. Given Cotton's strong national security stance and his criticism of President Biden's foreign policy, […]

