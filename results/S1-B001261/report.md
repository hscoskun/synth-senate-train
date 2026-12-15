# Baselines: meta-llama/Llama-3.1-8B-Instruct, no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 87.2 [85.2, 89.1] | 85.2 [82.8, 87.4] | 85.8 [83.6, 87.8] | 81.4 [78.2, 84.2] | 65.0 [45.0, 85.0] | 0.0 | – |
| **B-direct** | 87.2 [85.2, 89.1] | 85.2 [82.8, 87.4] | 85.8 [83.6, 87.8] | 81.4 [78.2, 84.2] | 65.0 [45.0, 85.0] | 0.0 | 3 |
| **B-cot** | 85.7 [83.7, 87.7] | 83.2 [81.0, 85.5] | 84.1 [81.8, 86.2] | 78.9 [75.7, 81.9] | 60.0 [40.0, 80.0] | 0.0 | 411 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 64.2 | – | – | – |
| Always Nay | 35.8 | – | – | – |
| Party line (caucus majority) | 98.4 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 88.4 | 92.1 | 90.2 |
| B-lp | Nay | 84.7 | 78.4 | 81.4 |
| B-direct | Yea | 88.4 | 92.1 | 90.2 |
| B-direct | Nay | 84.7 | 78.4 | 81.4 |
| B-cot | Yea | 86.6 | 92.0 | 89.2 |
| B-cot | Nay | 83.8 | 74.5 | 78.9 |

Predicted label counts (unweighted): B-lp: {'Yea': 820, 'Nay': 406}; B-direct: {'Yea': 820, 'Nay': 406}; B-cot: {'Yea': 836, 'Nay': 390}

## By vote margin

| Condition | close (<=10) (n=833) | mid (11-40) (n=230) | lopsided (>40) (n=163) |
|---|---|---|---|
| B-lp | 87.8 | 91.3 | 78.5 |
| B-direct | 87.8 | 91.3 | 78.5 |
| B-cot | 87.2 | 85.7 | 78.5 |

## By party

| Condition | R (n=1226) |
|---|---|
| B-lp | 87.2 |
| B-direct | 87.2 |
| B-cot | 85.7 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 0 | 0 | 1 |
| B-lp vs B-cot | 81 | 63 | 0.156 |
| B-direct vs B-cot | 81 | 63 | 0.156 |

## Sample outputs: B-cot

Mean 411 generated tokens; 0 hit the token limit.

**correct**: `s118-2-00004:B001261`, R-WY, On the Nomination; gold Nay, pred Nay

> To predict how Senator John Barrasso votes, let's analyze the information given step by step.
> 
> 1. **Party and Caucus**: Senator Barrasso is a Republican and caucuses with the Republicans. This means he is likely to vote in line with the Republican Party's stance on the issue.
> 
> 2. **State**: Senator Barrasso represents Wyoming, a state that tends to vote Republican in national elections. However, this information alone is not enough to determine his vote, as individual senators may have their own opinions on specific issues.
> 
> 3. **Record**: Senator Barrasso has a record of voting in line with the Republican Party on most issues. He has voted against many of the Biden administration's nominees and policies, indicating that he is likely to be conservative in his voting habits.
> 
> 4. **Speeches**: Senator Barrasso has given several recent speeches on the Senate floor, focusing on issues such as border security, national security, and the impact of Bidenomics on Americans. These speeches suggest that he is concerned about the current state of the country and is likely to vote in favor of policies that align with his conservative views.
> 
> 5. **Earlier Votes**: Senator Barrasso has voted against many of the Biden administration's nominees and policies, including several recent cloture motions and nominations. This suggests that he is likely to continue voting in line with the Republican Party's stance on the issue.
> 
> 6. **The Measure**: The measure up for a vote is the confirmation of S […]

**wrong**: `s118-2-00002:B001261`, R-WY, On the Nomination; gold Yea, pred Nay

> To predict how Senator John Barrasso votes, let's analyze the given information step by step.
> 
> 1. **Party and Caucus**: Senator Barrasso is a Republican, and he caucuses with the Republicans. This indicates that he is likely to vote in line with the Republican Party's stance on most issues.
> 
> 2. **State**: Senator Barrasso represents Wyoming, a state that tends to vote Republican in federal elections. This might influence his voting behavior, as he may be more likely to align with the views of his constituents.
> 
> 3. **Record**: Senator Barrasso has a record of voting in line with the Republican Party on most issues. He has been a strong supporter of conservative policies and has often opposed Democratic initiatives.
> 
> 4. **Speeches**: Senator Barrasso's recent floor speeches have focused on issues like border security, national security, and the impact of Bidenomics on Americans. These speeches suggest that he is concerned about issues that are often associated with conservative or Republican stances.
> 
> 5. **Earlier Votes**: Senator Barrasso's recent votes have been largely in line with the Republican Party's stance. He has voted against several Democratic nominees and initiatives, and has supported Republican-backed legislation.
> 
> 6. **The Measure**: The vote in question is on the nomination of John A. Kazen to be a U.S. District Judge for the Southern District of Texas. While this is a judicial nomination, Senator Barrasso's voting record suggests that he may be more likely to v […]

**party break**: `s118-2-00114:B001261`, R-WY, On the Motion; gold Nay, pred Yea

> To predict how Senator John Barrasso votes, let's analyze the information provided step by step.
> 
> 1. **Party and Caucus**: Senator Barrasso is a Republican, and he caucuses with the Republicans. This means he is likely to vote in line with the Republican Party's stance on the issue.
> 
> 2. **State**: Senator Barrasso represents Wyoming, a state that tends to vote Republican. However, this information alone is not enough to determine his vote, as individual senators can have their own opinions and voting records.
> 
> 3. **Record**: Senator Barrasso has a voting record that is generally consistent with the Republican Party's stance on various issues. However, we need to examine his recent votes to see if there are any patterns or exceptions.
> 
> 4. **Speeches**: Senator Barrasso has given several recent speeches, including one on electric vehicles, which suggests that he is concerned about government overreach and regulation. This could indicate that he might vote against measures that he perceives as overly restrictive or coercive.
> 
> 5. **Earlier Votes**: Senator Barrasso has voted on several measures recently, including H.R. 2882, which is the same bill that is up for a vote now. He has voted in favor of this bill in the past, but there have been some mixed votes.
> 
> 6. **Recent Votes**: Looking at his recent votes, Senator Barrasso has voted in favor of several measures, including the nomination of Leon Schydlower to be a United States District Judge for the Western District of Texas. H […]

