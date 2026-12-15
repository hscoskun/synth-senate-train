# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 82.8 [80.7, 85.0] | 82.9 [80.7, 85.0] | 82.7 [80.6, 84.9] | 81.4 [78.8, 83.9] | 70.9 [63.8, 78.7] | 0.0 | – |
| **B-direct** | 82.7 [80.5, 84.9] | 82.7 [80.6, 84.9] | 82.6 [80.4, 84.8] | 81.2 [78.7, 83.7] | 70.1 [63.0, 78.0] | 0.0 | 3 |
| **B-cot** | 74.9 [72.4, 77.3] | 73.6 [71.1, 75.9] | 73.8 [71.2, 76.1] | 68.6 [65.3, 71.8] | 71.7 [63.8, 79.5] | 0.0 | 425 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 54.9 | – | – | – |
| Always Nay | 45.1 | – | – | – |
| Party line (caucus majority) | 89.6 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 85.6 | 82.7 | 84.1 |
| B-lp | Nay | 79.7 | 83.1 | 81.4 |
| B-direct | Yea | 85.6 | 82.4 | 83.9 |
| B-direct | Nay | 79.4 | 83.1 | 81.2 |
| B-cot | Yea | 72.9 | 86.2 | 79.0 |
| B-cot | Nay | 78.5 | 61.0 | 68.6 |

Predicted label counts (unweighted): B-lp: {'Yea': 646, 'Nay': 572}; B-direct: {'Yea': 644, 'Nay': 574}; B-cot: {'Yea': 791, 'Nay': 427}

## By vote margin

| Condition | close (<=10) (n=822) | mid (11-40) (n=217) | lopsided (>40) (n=179) |
|---|---|---|---|
| B-lp | 83.8 | 79.3 | 82.7 |
| B-direct | 83.6 | 78.8 | 83.2 |
| B-cot | 73.2 | 74.2 | 83.2 |

## By party

| Condition | D (n=1218) |
|---|---|
| B-lp | 82.8 |
| B-direct | 82.7 |
| B-cot | 74.9 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 5 | 3 | 0.727 |
| B-lp vs B-cot | 166 | 69 | 2.11e-10 |
| B-direct vs B-cot | 166 | 71 | 6.07e-10 |

## Sample outputs: B-cot

Mean 425 generated tokens; 0 hit the token limit.

**correct**: `s118-2-00001:S001181`, D-NH, On the Cloture Motion; gold Yea, pred Yea

> To predict how Senator Jeanne Shaheen votes, let's analyze the given information step by step:
> 
> 1. **Party and Caucus**: Senator Shaheen is a Democrat and caucuses with the Democratic Party. This means she generally aligns with the party's stance on most issues.
> 
> 2. **State**: She represents New Hampshire, a state that tends to lean Democratic in federal elections.
> 
> 3. **Record**: Senator Shaheen has a long history of supporting Democratic policies and has been reelected multiple times, indicating her ability to appeal to her constituents.
> 
> 4. **Speeches**: In her recent floor speeches, Senator Shaheen has focused on issues like national security, childcare, and supporting Ukraine. These topics suggest she is concerned with issues that are often associated with the Democratic Party.
> 
> 5. **Earlier Votes**: Senator Shaheen has voted in favor of several nominations, including those for judges and other high-ranking officials. This pattern suggests she tends to support the confirmation of nominees, which is often a partisan issue.
> 
> 6. **Vote to Predict**: The question is about a cloture motion to confirm John A. Kazen to be a U.S. District Judge for the Southern District of Texas. Cloture motions are often used to limit debate on a nomination, and the outcome is often influenced by party affiliation.
> 
> Considering these factors, it is likely that Senator Shaheen will vote in favor of the cloture motion, as she has done in similar situations in the past. This would be consistent wi […]

**wrong**: `s118-2-00008:S001181`, D-NH, On the Motion to Table; gold Yea, pred Nay

> To predict Jeanne Shaheen's vote, let's analyze the information step by step:
> 
> 1. **Senator's Party and Caucus**: Jeanne Shaheen is a Democrat and caucuses with the Democratic Party. This suggests that she will likely vote in line with her party's stance on most issues.
> 
> 2. **State**: Shaheen represents New Hampshire, a state that tends to lean Democratic in national elections. However, this information alone is not enough to determine her vote on a specific issue.
> 
> 3. **Record**: Shaheen has a long record of voting on various issues, but we need to look at her recent votes to understand her current stance. She has been voting in favor of various nominations, including judges and commissioners, which suggests that she is supportive of the current administration's appointments.
> 
> 4. **Speeches**: Shaheen has given several recent speeches, including one on childcare, which highlights her concern for working families and access to affordable childcare. This suggests that she is supportive of social welfare issues and may be more likely to vote in favor of measures that benefit vulnerable populations.
> 
> 5. **Earlier Votes**: Shaheen has voted in favor of various measures, including the supplemental funding request for Ukraine and Israel, which suggests that she is supportive of foreign policy initiatives that benefit these countries.
> 
> 6. **The Measure**: The resolution (S.Res. 504) requests information on Israel's human rights practices, which may be a contentious issue. However, g […]

**party break**: `s118-2-00101:S001181`, D-NH, On the Joint Resolution; gold Nay, pred Yea

> To predict how Senator Jeanne Shaheen votes on the Joint Resolution S.J.Res. 62, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Senator Shaheen is a Democrat and caucuses with the Democratic Party. This suggests that she will generally vote in line with her party's positions.
> 
> 2. **State**: Senator Shaheen represents New Hampshire, a state that tends to lean Democratic. However, this information alone is not enough to determine her vote on this specific resolution.
> 
> 3. **Record**: Senator Shaheen has a record of supporting various legislation, including bills related to infrastructure, antitrust, and security. However, there is no specific information on her voting record regarding agricultural imports or the Animal and Plant Health Inspection Service.
> 
> 4. **Speeches**: In her recent floor speeches, Senator Shaheen has emphasized the importance of supporting Ukraine, strengthening competition policy, and providing critical support for various programs. While these speeches do not directly address the issue at hand, they suggest that she is willing to take a strong stance on issues that she believes are important.
> 
> 5. **Earlier Votes**: Senator Shaheen has voted in favor of several nominations and bills, including those related to labor, veterans affairs, and antitrust. However, there is no specific information on her voting record regarding agricultural imports or the Animal and Plant Health Inspection Service.
> 
> 6. **The Measure**: The Joint Resolution  […]

