# Baselines: Llama-3.1-8B-Instruct (B-lp, B-direct, B-cot) and base Llama-3.1-8B (B-cot-base), no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 87.2 [85.2, 89.1] | 85.2 [82.8, 87.4] | 85.8 [83.6, 87.8] | 81.4 [78.2, 84.2] | 65.0 [45.0, 85.0] | 0.0 | – |
| **B-direct** | 87.2 [85.2, 89.1] | 85.2 [82.8, 87.4] | 85.8 [83.6, 87.8] | 81.4 [78.2, 84.2] | 65.0 [45.0, 85.0] | 0.0 | 3 |
| **B-cot** | 85.7 [83.7, 87.7] | 83.2 [81.0, 85.5] | 84.1 [81.8, 86.2] | 78.9 [75.7, 81.9] | 60.0 [40.0, 80.0] | 0.0 | 411 |
| **B-cot-base** | 70.4 [68.0, 72.8] | 65.2 [62.6, 67.6] | 65.7 [62.9, 68.3] | 53.0 [48.5, 56.9] | 35.0 [15.0, 55.0] | 0.0 | 242 |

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
| B-cot-base | Yea | 73.8 | 83.6 | 78.4 |
| B-cot-base | Nay | 61.4 | 46.7 | 53.0 |

Predicted label counts (unweighted): B-lp: {'Yea': 820, 'Nay': 406}; B-direct: {'Yea': 820, 'Nay': 406}; B-cot: {'Yea': 836, 'Nay': 390}; B-cot-base: {'Yea': 892, 'Nay': 334}

## By vote margin

| Condition | close (<=10) (n=833) | mid (11-40) (n=230) | lopsided (>40) (n=163) |
|---|---|---|---|
| B-lp | 87.8 | 91.3 | 78.5 |
| B-direct | 87.8 | 91.3 | 78.5 |
| B-cot | 87.2 | 85.7 | 78.5 |
| B-cot-base | 70.6 | 71.3 | 68.1 |

## By party

| Condition | R (n=1226) |
|---|---|
| B-lp | 87.2 |
| B-direct | 87.2 |
| B-cot | 85.7 |
| B-cot-base | 70.4 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 0 | 0 | 1 |
| B-lp vs B-cot | 81 | 63 | 0.156 |
| B-lp vs B-cot-base | 286 | 80 | 2.71e-28 |
| B-direct vs B-cot | 81 | 63 | 0.156 |
| B-direct vs B-cot-base | 286 | 80 | 2.71e-28 |
| B-cot vs B-cot-base | 266 | 78 | 3.8e-25 |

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


## Sample outputs: B-cot-base

Mean 242 generated tokens; 111 hit the token limit.

**correct**: `s118-2-00002:B001261`, R-WY, On the Nomination; gold Yea, pred Yea

> First, John Barrasso is a Republican. Second, he is a member of the Senate Republican Conference. Third, he is from Wyoming. Fourth, he has been in the Senate since 2007. Fifth, he was appointed to the Senate after the death of Craig L. Thomas in 2007. Sixth, he was elected to finish Thomas's term in 2008 and reelected in 2012 and 2018. Seventh, in 2018, Barrasso was selected as chair of the Senate Republican Conference.
> 
> Now let's think about what this measure does and how it is framed.
> 
> This measure is about confirming John A. Kazen to be U.S. District Judge for the Southern District of Texas.
> 
> The measure has been introduced by Senator Cornyn (R-TX) and cosponsored by Senator Cruz (R-TX).
> 
> The measure has been reported out of committee with a favorable report.
> 
> The measure has been considered by the full Senate on two occasions: once on November 30th and again on December 5th.
> 
> On both occasions, there were no objections raised to the nomination.
> 
> On both occasions, there were no amendments offered or debated.
> 
> On both occasions, there were no roll-call votes taken on this nomination.
> 
> On both occasions, there were no recorded votes taken on this nomination.
> 
> On both occasions, there were no objections raised to this nomination during debate or discussion time.
> 
> On both occasions, there were no objections raised to this nomination during debate or discussion time by any Senators who are not from Texas or who are not Republicans.
> 
> Therefore I predict that John Barrasso will […]

**wrong**: `s118-2-00003:B001261`, R-WY, On the Cloture Motion; gold Nay, pred Yea

> First, the senator's party and caucus. The senator is a Republican, and the caucus is Republicans. Second, the state. The senator is from Wyoming. Third, the record. The senator has voted with his party 95% of the time in this Congress. Fourth, speeches. The senator has not given any recent floor speeches on this issue. Fifth, earlier votes. The senator has not voted on this issue before.
> 
> So let's think about what the measure does and how it is framed.
> 
> The measure is to confirm S.Kato Crews to be U.S.District Judge for the District of Colorado.
> 
> The measure is framed as follows: "Motion to Invoke Cloture: S.Kato Crews to be U.S.District Judge for the District of Colorado".
> 
> So let's think about what that means.
> 
> The measure would confirm S.Kato Crews to be U.S.District Judge for the District of Colorado.
> 
> That means that if confirmed, S.Kato Crews would become a judge in a federal district court in Colorado.
> 
> That means that if confirmed, S.Kato Crews would have authority to hear cases and make decisions in federal district court in Colorado.
> 
> That means that if confirmed, S.Kato Crews would have authority to interpret and apply federal law in cases that come before him or her in federal district court in Colorado.
> 
> That means that if confirmed, S.Kato Crews would have authority to make decisions that could affect people's lives and livelihoods in Colorado.
> 
> That means that if confirmed, S.Kato Crews would have authority to make decisions that could affect businesses and in […]

**party break**: `s118-2-00114:B001261`, R-WY, On the Motion; gold Nay, pred Yea

> First, the bill is about the Morris K. Udall and Stewart L. Udall Trust Fund, which is a fund for Native American students to study environmental science and policy. The bill reauthorizes the fund for 5 years, with a $10 million increase in funding each year. Second, John Barrasso is a Republican senator from Wyoming, a state with a large Native American population. He has been supportive of Native American issues in the past and has worked to increase funding for Native American programs. Third, the bill has bipartisan support and was passed by both chambers of Congress with overwhelming majorities. This suggests that it is likely to be signed into law by President Biden, who has also been supportive of Native American issues. Fourth, John Barrasso has a strong record of supporting environmental causes and policies that benefit Native Americans. He has voted in favor of bills that protect tribal lands and resources, as well as bills that promote clean energy development on tribal lands. Finally, John Barrasso's vote on this bill aligns with his previous votes on similar legislation and his overall record on environmental issues and support for Native Americans. Therefore, I predict that John Barrasso will vote "Yea" on this motion to concur in the House amendment to the Senate amendment to H.R. 2882.

