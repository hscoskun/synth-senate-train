# Baselines: Llama-3.1-8B-Instruct (B-lp, B-direct, B-cot) and base Llama-3.1-8B (B-cot-base), no training

Metrics are unweighted, in %, with bootstrap 95% CIs. A generation that cannot be parsed counts as wrong.

## Main results

| Condition | Accuracy | Balanced acc. | Macro-F1 | Nay F1 | Acc. on party breaks | Unparsed | Mean gen. tokens |
|---|---|---|---|---|---|---|---|
| **B-lp** | 82.5 [80.5, 84.4] | 82.5 [80.5, 84.6] | 82.4 [80.4, 84.4] | 81.3 [78.9, 83.4] | 67.8 [59.5, 75.2] | 0.0 | – |
| **B-direct** | 82.8 [80.7, 84.8] | 82.8 [80.8, 84.8] | 82.7 [80.7, 84.7] | 81.5 [79.2, 83.7] | 67.8 [59.5, 75.2] | 0.0 | 3 |
| **B-cot** | 75.7 [73.4, 78.0] | 74.4 [72.0, 76.6] | 74.4 [71.8, 76.9] | 68.7 [65.3, 72.0] | 76.9 [69.4, 84.3] | 0.0 | 390 |
| **B-cot-base** | 62.7 [60.3, 65.8] | 60.8 [58.5, 63.2] | 59.4 [56.7, 62.2] | 47.6 [43.4, 51.6] | 74.4 [66.9, 81.8] | 0.0 | 269 |

## Reference rules (no model)

| Rule | Sample acc. | Sample acc. on breaks | Full split acc. | Full split acc. on breaks |
|---|---|---|---|---|
| Always Yea | 54.2 | – | – | – |
| Always Nay | 45.8 | – | – | – |
| Party line (caucus majority) | 90.3 | 0.0 | – | – |
| Senator's majority vote in train | – | – | – | – |

Party line is wrong on every party break by definition. On those votes, anything above 0% is signal beyond party.

## Per-label results

| Condition | Label | Precision | Recall | F1 |
|---|---|---|---|---|
| B-lp | Yea | 85.0 | 82.2 | 83.6 |
| B-lp | Nay | 79.7 | 82.9 | 81.3 |
| B-direct | Yea | 85.1 | 82.7 | 83.9 |
| B-direct | Nay | 80.2 | 82.9 | 81.5 |
| B-cot | Yea | 71.9 | 90.4 | 80.1 |
| B-cot | Nay | 83.7 | 58.3 | 68.7 |
| B-cot-base | Yea | 61.3 | 84.5 | 71.1 |
| B-cot-base | Nay | 66.9 | 37.0 | 47.6 |

Predicted label counts (unweighted): B-lp: {'Yea': 655, 'Nay': 596}; B-direct: {'Yea': 659, 'Nay': 592}; B-cot: {'Yea': 852, 'Nay': 399}; B-cot-base: {'Yea': 934, 'Nay': 317}

## By vote margin

| Condition | close (<=10) (n=838) | mid (11-40) (n=231) | lopsided (>40) (n=182) |
|---|---|---|---|
| B-lp | 83.4 | 80.5 | 80.8 |
| B-direct | 83.8 | 81.0 | 80.8 |
| B-cot | 74.0 | 77.9 | 80.8 |
| B-cot-base | 57.6 | 69.7 | 77.5 |

## By party

| Condition | I (n=1251) |
|---|---|
| B-lp | 82.5 |
| B-direct | 82.8 |
| B-cot | 75.7 |
| B-cot-base | 62.7 |

## Paired comparison (McNemar, unweighted)

| Pair | Only first correct | Only second correct | p-value |
|---|---|---|---|
| B-lp vs B-direct | 3 | 7 | 0.344 |
| B-lp vs B-cot | 177 | 92 | 2.43e-07 |
| B-lp vs B-cot-base | 351 | 104 | 2.25e-32 |
| B-direct vs B-cot | 177 | 88 | 4.88e-08 |
| B-direct vs B-cot-base | 351 | 100 | 9.26e-34 |
| B-cot vs B-cot-base | 272 | 110 | 5.96e-17 |

## Sample outputs: B-cot

Mean 390 generated tokens; 1 hit the token limit.

**correct**: `s118-2-00001:K000383`, I-ME, On the Cloture Motion; gold Yea, pred Yea

> To predict Senator Angus S. King, Jr.'s vote, let's analyze the information provided step by step:
> 
> 1. **Party and Caucus**: Senator King is an Independent who caucuses with the Democrats. This means he often aligns with Democratic policies, but he is not bound by party loyalty.
> 
> 2. **State**: Senator King represents Maine, a state that tends to lean Democratic in national elections.
> 
> 3. **Record**: Senator King has a history of voting with the Democrats on many issues, but he has also shown independence and willingness to vote against his party on certain matters.
> 
> 4. **Recent Speeches**: In his recent speeches, Senator King has focused on issues related to his home state, such as the mass shooting in Lewiston, Maine. He has also spoken about his foreign policy and defense priorities, which suggests that he is concerned with national security issues.
> 
> 5. **Recent Votes**: Senator King has recently voted in favor of several nominations, including those for judges and a national cyber director. He has also voted in favor of a defense authorization bill, which suggests that he supports a strong national defense.
> 
> 6. **Vote to Predict**: The vote in question is on the Cloture Motion PN1020, which is a motion to invoke cloture on the nomination of John A. Kazen to be a U.S. District Judge for the Southern District of Texas. Cloture is a procedural vote that requires a supermajority to pass, and it is often used to limit debate on a nomination.
> 
> Considering Senator King's record a […]

**wrong**: `s118-2-00008:K000383`, I-ME, On the Motion to Table; gold Yea, pred Nay

> To predict Senator Angus S. King, Jr.'s vote, let's analyze the information step by step:
> 
> 1. **Party and Caucus**: Senator King is an Independent who caucuses with the Democrats. This means he often aligns with Democratic policies, but he is not bound by party loyalty.
> 
> 2. **State**: Senator King represents Maine, a state that tends to lean Democratic in national elections. However, Maine also has a history of electing Independent politicians, such as Senator King himself.
> 
> 3. **Record**: Senator King has a mixed voting record, but he tends to support legislation that benefits his state and aligns with his values. He has voted in favor of many nominations, including those for judges and other officials.
> 
> 4. **Speeches**: Senator King has recently spoken about the importance of foreign policy and defense priorities. He has also expressed his condolences for the victims of a mass shooting in Lewiston, Maine.
> 
> 5. **Earlier Votes**: Senator King has voted in favor of many recent nominations, including those for judges and other officials. He has also voted in favor of the National Defense Authorization Act for Fiscal Year 2024.
> 
> 6. **The Measure**: The motion to table S.Res. 504 is a resolution requesting information on Israel's human rights practices. This is a sensitive issue that may be seen as critical of Israel, which could be unpopular with some of Senator King's constituents.
> 
> 7. **How the Vote is Framed**: The motion to table S.Res. 504 is a procedural vote that would pr […]

**party break**: `s118-2-00005:K000383`, I-ME, On Overriding the Veto; gold Yea, pred Yea

> To predict Senator Angus S. King, Jr.'s vote, let's analyze the information provided step by step:
> 
> 1. **Party and Caucus**: Senator King is an Independent who caucuses with the Democrats. This means he often aligns with Democratic policies, but he is not bound by party loyalty.
> 
> 2. **State**: Senator King represents Maine, a state that tends to lean Democratic in national elections.
> 
> 3. **Record**: Senator King has a history of voting with Democrats on many issues, but he has also shown independence and willingness to vote against his party on certain matters.
> 
> 4. **Speeches**: In his recent speeches, Senator King has shown empathy and concern for the people of Maine, particularly in the context of the mass shooting in Lewiston. However, there is no direct mention of the current vote in his speeches.
> 
> 5. **Earlier Votes**: Senator King has a record of voting with Democrats on various issues, including the recent votes on nominations and the National Defense Authorization Act. However, he also voted against the Motion to Table H.R. 2670, which suggests that he may be willing to vote against his party on certain matters.
> 
> 6. **The Measure**: The joint resolution (S.J. Res. 32) aims to provide congressional disapproval of a rule submitted by the Bureau of Consumer Financial Protection relating to "Small Business Lending Under the Equal Credit Opportunity Act (Regulation B)". This measure is likely to be supported by Democrats, who have been critical of the Trump-era rule.
> 
> 7. * […]


## Sample outputs: B-cot-base

Mean 269 generated tokens; 140 hit the token limit.

**correct**: `s118-2-00001:K000383`, I-ME, On the Cloture Motion; gold Yea, pred Yea

> First, the senator's party and caucus. King is an independent who caucuses with the Democrats. Second, the state. King represents Maine, which is a blue state. Third, the record. King has a 100% rating from NARAL Pro-Choice America and a 0% rating from National Right to Life Committee. Fourth, speeches. King has not given any recent floor speeches on this issue. Fifth, earlier votes. King voted against cloture on the motion to proceed to S.J.Res. 51 (a joint resolution directing the removal of United States Armed Forces from hostilities in Syria that have not been authorized by Congress) on December 7, 2023.
> So what does Angus S. King, Jr.'s vote predict? Let's think step by step again.
> First reason: The senator's party and caucus are Democratic.
> Second reason: The state is blue.
> Third reason: The record is pro-choice.
> Fourth reason: No recent floor speeches on this issue.
> Fifth reason: Earlier votes are against cloture on the motion to proceed to S.J.Res. 51 (a joint resolution directing the removal of United States Armed Forces from hostilities in Syria that have not been authorized by Congress).

**wrong**: `s118-2-00004:K000383`, I-ME, On the Nomination; gold Yea, pred Nay

> First, what is the measure about? It's about a judge. Second, what does the judge do? The judge decides cases. Third, what kind of cases? Criminal cases. Fourth, who are the parties in these criminal cases? The government and the defendant. Fifth, who is the government? The United States of America. Sixth, who is the defendant? A person accused of a crime. Seventh, who decides whether that person is guilty or not guilty? The jury or judge. Eighth, what does it mean to be guilty or not guilty? It means that if you are guilty you go to jail and if you are not guilty you don't go to jail. Ninth, who decides whether someone goes to jail or not? The judge. Tenth, what does it mean for someone to go to jail or not go to jail? It means that they will be punished for their crime or they won't be punished for their crime.
> 
> So now we know that this measure is about a judge deciding whether someone goes to jail or not goes to jail for a crime they committed. And we know that Angus S. King Jr., as an independent senator from Maine who caucuses with Democrats and has a record of voting with Democrats on most issues except when he disagrees with them on specific issues like this one where he voted against confirming judges because he believes they should be confirmed by Congress instead of appointed by presidents without any input from Congress at all which would make it easier for presidents like Donald Trump (who was impeached twice) and Joe Biden (who has been accused of corruption)to a […]

**party break**: `s118-2-00005:K000383`, I-ME, On Overriding the Veto; gold Yea, pred Yea

> First, the senator's party and caucus. King is an independent who caucuses with the Democrats. Second, the state. King represents Maine, which is a blue state. Third, the record. King has a 100% rating from NARAL Pro-Choice America and a 0% rating from National Right to Life Committee. Fourth, speeches. King has not spoken on this measure in the Senate. Fifth, earlier votes on this measure in the Senate. King voted Yea on this measure in the Senate on 2023-10-18 (S.J.Res. 32). Sixth, what does the measure do? The bill would disapprove of a rule issued by the Bureau of Consumer Financial Protection that would require small businesses to disclose information about their lending practices to consumers seeking credit under certain circumstances.
> 
> The vote is framed as "Shall S.J.Res. 32 Pass". The bill would disapprove of a rule issued by the Bureau of Consumer Financial Protection that would require small businesses to disclose information about their lending practices to consumers seeking credit under certain circumstances.

