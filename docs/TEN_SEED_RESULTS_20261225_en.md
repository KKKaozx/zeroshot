# Default-Task Test on Ten Seeds and Analysis of the Saved VLA-Adapter Data: Results

25 December 2026. The rules and predictions were fixed before the results were seen, except where stated. Section 9 contains observations made after seeing the results.

## 1. Summary

- **On our own policy, failed paraphrases did not go to the default task of their own seed more often than to the defaults of other seeds.** This holds with and without paraphrase augmentation, and in the supplementary test on all ten seeds.
- Different training seeds can have different default tasks, but only four of the ten seeds without augmentation have a clear one.
- In VLA-Adapter, the rate of the default task rises with the distance from the original instruction. The first action chunk does not move specifically towards the chunk for the empty instruction.
- The rule "the default is the task whose first actions are closest to the output without an instruction" never named the default task.

## 2. Runs

| Evaluation | Models | Episodes |
|---|---|---|
| Ten seeds, LIBERO-Goal, original instructions and five test paraphrases per task | 20 (seeds 42–51, without and with paraphrase augmentation) | 35,000 |
| Empty instruction, ten scenes, 50 initial states | 26 (the 20 above, and six with counterfactual instructions) | 13,000 |
| "do something" and "xxx", ten scenes, 10 initial states | 26 | 5,200 |

All runs are complete and use the same policy files. "Completed task" means the first of the ten goal conditions that becomes true. For a failed paraphrase, its own task is not counted.

## 3. Default task of each seed

The default is the task completed most often in the 500 episodes with an empty instruction, with at least 10 completions. "On cabinet" stands for "on top of the cabinet".

| Seed | Without augmentation: default (count) | Any task completed | With paraphrase augmentation: default (count) | Any task completed |
|---|---|---|---|---|
| 42 | none | 10 | bowl on cabinet (14) | 19 |
| 43 | none | 10 | none | 9 |
| 44 | bowl on cabinet (105) | 111 | bowl on cabinet (35) | 38 |
| 45 | none | 20 | none | 9 |
| 46 | none | 7 | open middle drawer (28) | 39 |
| 47 | none | 9 | bowl on the plate (14) | 34 |
| 48 | bowl on the stove (52) | 71 | bowl on cabinet (88) | 110 |
| 49 | none | 23 | none | 8 |
| 50 | bowl on cabinet (10) | 19 | bowl on cabinet (55) | 56 |
| 51 | wine bottle on cabinet (141) | 260 | turn on the stove (32) | 57 |

- Some task is completed in 10.8% of the episodes without augmentation and in 7.6% with it.
- Two defaults without augmentation are uncertain. Seed 50 is exactly at the threshold, with "open the middle drawer" at 9. For seed 51, "wine bottle on the rack" has 119 completions, and it is the more frequent task on states 0–24.

## 4. Do failed paraphrases go to the default task of their own seed?

Only failed episodes that complete another task are used, and only those whose own task is not the default. The p-values come from 10,000 random reassignments of the defaults to the seeds.

| | Without augmentation | With paraphrase augmentation |
|---|---|---|
| Failed paraphrase episodes | 8,579 | 7,912 |
| Of these, another task completed | 339 (4.0%) | 230 (2.9%) |
| Seeds with a default; different defaults | 4; 3 | 7; 4 |
| Episodes in the main test | 136 | 129 |
| To the default of the own seed | 42.3% | 38.0% |
| To the defaults of the other seeds | 46.3% | 40.6% |
| Main test | p = 0.92 | p = 0.88 |
| Each seed with equal weight | p = 0.75 | p = 0.12 |
| Supplementary test, all ten seeds: difference | +0.028, p = 0.37 | −0.014, p = 0.83 |

- With four seeds and three different defaults there are only 12 distinct assignments, so the smallest possible p-value of the main test without augmentation is 0.083. This test could not reach significance. With augmentation the smallest possible p-value is about 0.005, so that test could.
- The supplementary test compares the destinations with the full distribution of tasks completed under the empty instruction, without a threshold. It was fixed after the empty-instruction results of 20 models had been seen, and before any destination of a failed paraphrase had been seen.

How often each guess names the completed task, with 95% intervals over seeds:

| Guess | Without augmentation | With paraphrase augmentation |
|---|---|---|
| Default task of the own seed | 41% (3–77%) | 38% (4–71%) |
| Nearest task in the CLIP text features, the same for all seeds | 82% (65–91%) | 85% (69–96%) |
| Nearest task by the first action chunk, per seed | 73% (59–88%) | 16% (6–33%) |
| Most frequent destination of all seeds | 78% (64–88%) | 67% (37–93%) |

The nearest task in the text features is not clearly better than always naming the most frequent destination, "bowl on top of the cabinet". Half of the wrong-task episodes also come from two sentences (section 9). This is therefore not evidence for the nearest-task explanation.

## 5. The rule for the default task, and the other two non-instructions

- **Rule.** Without augmentation it names the default in 0 of 4 seeds, and with augmentation in 0 of 7. The default has a mean rank of 4.8 and 6.1 among the ten tasks (5.5 by chance). Including the gripper dimension does not change the number of correct cases. By the rule fixed in advance, fewer than five seeds with a default means "undecided" for the models without augmentation. In VLA-Adapter the default task ranks 5th to 9th.
- **Non-instructions.** The most frequent task agrees in 11 of 18 comparisons between the empty instruction and "do something", in 7 of 8 between the empty instruction and "xxx", and in 4 of 6 between the other two. Only cases with at least five completions and no tie are compared.

## 6. Control for holding still

Holding still means that the arm moves less than 10 cm in the whole episode. No model of the four-condition experiment does this for a valid paraphrase (24 models on LIBERO-Goal and LIBERO-Object). The six LIBERO-Goal models trained with counterfactual instructions also never do it for the empty instruction, in 3,000 episodes. The four-condition experiment therefore cannot show whether learning to hold still carries over to valid paraphrases.

## 7. Adapter output of our own policy

- **Gap between the own task and the nearest other task**, for the LIBERO-Para paraphrases on states 0–4: 0.275 without and 0.301 with augmentation, larger in 8 of 10 seeds, p = 0.037. The increase for "turn on the stove" is 0.384, in all ten seeds. The mean change over the other nine tasks is about −0.013, and four of them decrease.
- Seven sentences equal to a training paraphrase were removed, not six as stated in the addendum; the seventh differs only in the final punctuation mark. The p-value is the same when none is removed.
- **Prediction of failure within a task** (AUC, mean of ten seeds): distance to the own original instruction 0.58 without and 0.55 with augmentation; closeness to the empty instruction 0.53 and 0.50. All four values are weak.

## 8. Saved VLA-Adapter data

| Test | Result | By the rule | My prediction |
|---|---|---|---|
| 1. The further from the original instruction, the closer the first chunk is to that of the empty instruction | rank correlation −0.19 (at most −0.3 required) | not supported | supported |
| 2. The target is the empty instruction and not something else | closeness 0.17 to the empty instruction, 0.13 to the mean of the ten originals, 0.25 to the nearest other task | not supported | not supported |
| 3. Closeness to the empty instruction predicts all failures | AUC 0.69; nearest other task 0.80; distance to the own original 0.90 | not supported | supported |
| 4. The rate of the default task rises with distance | 1.5% in the nearest tenth, 31% in the farthest; rises in all nine tasks | supported | supported |
| 5. The distribution of completed tasks resembles that of the empty instruction | total variation distance 0.23, against 0.48 for the nearest-task prediction | supported | supported |
| 6. The nearest task explains the 185 paraphrases that lead to a task other than the default | named correctly in 28% (50% required) | not supported | supported |

- From the nearest to the farthest tenth, success falls from 81% to 16%.
- **Test 1 depends on how the distance is computed.** The scaling fixed in advance enlarges noise in the gripper dimension. Without this dimension the correlation is −0.47, which would meet the requirement. This was found after the results. Tests 2 and 3 are not supported under any of the four distances tried.
- **First object moved.** In 46% of the failures with no completed task, in the five tasks examined, nothing is moved. When something is moved, the bowl is the first object in an estimated 28% of the cases.

## 9. Observations made after seeing the results

**Two sentences with "on top of" account for about half of the wrong-task episodes of our own policy**: 168 of 339 without augmentation and 115 of 230 with it. All but one of these episodes end with the bowl on top of the cabinet. Each value below is a mean over ten seeds:

| Task and models | Bowl on top of the cabinet: this sentence / other four | Success: this sentence / other four |
|---|---|---|
| Stove, without augmentation | 46.8% / 0.1% | 15.2% / 59.9% (p = 0.012) |
| Plate, without augmentation | 20.4% / 0.1% | 12.8% / 36.7% (p = 0.028) |
| Stove, with paraphrase augmentation | 27.2% / 0% | 36.8% / 67.6% (p = 0.014) |
| Plate, with paraphrase augmentation | 18.4% / 0% | 14.0% / 40.2% (p = 0.027) |

- Among the ten original instructions, only the two cabinet tasks contain "on top of". The original instructions and the training paraphrases for the stove and the plate use only "on".
- **This is a hypothesis, not a result.** There is one such sentence per task, it differs from the others in more than this phrase, and the p-values were computed after the effect had been seen. Sentences that differ only in this phrase are needed to test it.
- **The phrase does not explain VLA-Adapter.** In LIBERO-Para, no paraphrase for the stove or the plate contains "top of", and 26% and 32% of these paraphrases still lead to the bowl on top of the cabinet.
- Two other groups remain unexplained: "push the plate" leading to the middle drawer (50 episodes without augmentation), and "wine bottle on the rack" leading to the top of the cabinet (69 episodes with augmentation).

## 10. Predictions for the ten-seed test

| Prediction | Result |
|---|---|
| Some task is completed in 5–15% of the empty-instruction episodes | correct (10.8% and 7.6%) |
| At least three different defaults among the ten seeds (65% confident) | correct (3 without augmentation) |
| Main test supported 40%, undecided 40%, not supported 20% | not supported by the rule, but the test without augmentation had no power |
| Supplementary test supported (55% confident) | wrong |
| Both other non-instructions lead to fewer completions than the empty instruction | wrong for "do something" (18.3% against 10.5% on the same states, without augmentation) |
| At the adapter output, the distance to the own original instruction predicts failure better than closeness to the empty instruction (75% confident) | correct, but both are weak |

## 11. Limits

- All results on our own policy come from one scene and ten tasks, and the policy completes only 31% (without augmentation) and 37% (with augmentation) of the paraphrase episodes.
- Our own policy rarely completes another task, so the test says little about failures in which nothing is completed.
- The result does not refute the default-task explanation for VLA-Adapter. It gives no evidence that the explanation carries over to our own policy.
