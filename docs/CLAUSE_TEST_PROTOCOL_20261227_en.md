# Clause Test: "on top of" in a Clause about Somebody Else

27 December 2026. **No episode has been run.** The test follows the suggestion in your letter. It needs no training and uses the 20 existing models. The sentences, the criteria and the predictions below are fixed before the first run.

## 1. Question

In the phrase test, our policy put the bowl or the wine bottle on the cabinet in 36.2% of the episodes when it heard "on top of", as in "put the bowl **on top of** the plate", and in 1.0% with "onto". The other three phrases (turn on, open the, push … to the front of) had no such effect, but they stood in a clause about somebody else's action. There are two possible explanations:

1. **The place in the sentence matters.** The phrase must be in the command to mislead the robot.
2. **The phrase acts on its own.** It misleads the robot wherever it stands.

This test puts "on top of" into such a clause.

## 2. Sentences

There are three versions. **All have one clause and one command**, and only the place of "on top of" differs:

| Version | Example |
|---|---|
| Control ("onto" twice) | While I put the cup **onto** the shelf, now put the bowl **onto** the plate |
| Phrase in the clause | While I put the cup **on top of** the shelf, now put the bowl **onto** the plate |
| Phrase in the command | While I put the cup **onto** the shelf, now put the bowl **on top of** the plate |

**The third version is an addition to your suggestion**, for two reasons:

- The second and third versions contain **exactly the same words**, so a difference between them can only come from where the phrase stands.
- If the phrase has no effect in the clause, it must be ruled out that the added clause alone removes the effect. The third version checks this.

**Design:** 3 tasks × 5 openings × 2 orders × 3 versions = **90 sentences**.

- **Tasks:** bowl on the plate, bowl on the stove, wine bottle on the rack, as in the phrase test.
- **Orders:** the clause comes first in half of the sentences and last in the other half, so that the phrase is early and late in the sentence equally often.
- **Clauses:** cup / shelf (your example), lamp / desk, book / chair, hat / bench, vase / piano.

**One difference from your example:** the command says "**onto** the plate" and not "on the plate". Otherwise the versions could not use the same words.

**Checked automatically:** the 90 sentences are all different and were not used in training or in the earlier tests. "Onto", "while" and the ten new nouns appear in no training sentence. "On top of" appears only in the training sentences of the two cabinet tasks.

## 3. Runs

| Item | Setting |
|---|---|
| Models | seeds 42–51, without augmentation and with paraphrase augmentation: the same 20 models as in the phrase test |
| Initial states | 25–34, as in the "on top of" part of the phrase test |
| Action noise | the same for all sentences of one task and state |
| Episodes | 900 per model, **18,000** in total |
| Time | about 2 hours per job of two models; 10 jobs, about 19 job hours, estimated from the measured speed of the phrase test |

The same states and noise make it possible to compare the results with those without a clause.

## 4. Main tests

**Measure:** the share of episodes in which the cabinet task with the same object is completed (bowl on the cabinet for the bowl sentences, wine bottle on the cabinet for the bottle sentences). The two orders are pooled, and are also reported separately.

**Method:** the ten models without augmentation, paired by seed, exact two-sided Wilcoxon test.

**Step 1, can the test be used?** Phrase in the command minus control. Only if the difference is at least 10 percentage points with p < 0.05 are the main tests interpreted. Otherwise the result is reported as "cannot be decided".

**Step 2, two main tests with a Holm correction:**

| | Comparison | Criterion |
|---|---|---|
| Test 1 | phrase in the clause minus control | at least 5 points and corrected p < 0.05 |
| Test 2 | phrase in the command minus phrase in the clause | the same |

**Conclusions:**

| Test 1 | Test 2 | Conclusion |
|---|---|---|
| not supported | supported | **The place matters:** the same words mislead the robot more when the phrase is in the command |
| supported | supported | The phrase also acts in the clause, but more strongly in the command |
| supported | not supported | The phrase acts in both places, and no difference between them is detected |
| not supported | not supported | Cannot be decided |

- **When the effect may be said to disappear:** it is not enough that Test 1 is not supported. The upper limit of the 95% interval of the difference must also be below 5 points. Otherwise only "no effect was detected" is written.
- A significant difference in the opposite direction is reported as such and does not count as support.

**Secondary, as a supplement only:** the ten models with paraphrase augmentation; each order, task and clause separately; the success rate of the instructed task; the comparison with the earlier results without a clause. The values of every seed are reported.

**Power:** in a simulation with the spread between seeds seen in the phrase test, a true difference of 8 points is detected in about 98% of the cases, and one of 5 points in about half.

## 5. Nearest training instruction (text only, no policy was run)

The nearest of the ten training instructions was found with the frozen CLIP text features, as before.

| Version | Nearest is the instructed task | Nearest is the cabinet task |
|---|---|---|
| Control | 20/30 | 2/30 |
| Phrase in the clause | 3/30 | **23/30** |
| Phrase in the command | 0/30 | **26/30** |

**This helps the interpretation.** Most sentences of the second and third versions are nearest to the cabinet task, in similar numbers. With the clause first, both have 11 of 15, and their average similarity to the cabinet task is the same (0.20). If only the third version misleads the robot, the similarity of the whole sentence cannot explain it. With the clause last, the two versions are not fully equal (12/15 and 15/15), which is another reason to report the orders separately.

## 6. Predictions

| | Prediction | Confidence |
|---|---|---|
| The phrase in the command still misleads the robot (step 1 is passed) | yes, by 15–40 points | 95% |
| Test 1: the phrase in the clause misleads the robot | **no**, 0–5 points | 75% |
| Test 2: the phrase misleads more in the command than in the clause | yes | 90% |
| The effect can be said to disappear (upper limit below 5 points) | yes | 65% |
| Models with paraphrase augmentation: Test 2 has the same direction | yes | 85% |

**The predictions are not blind.** The results of the phrase test are known. There, sentences with the clause first were often nearest to another task, yet that task was completed in only 0.6% of their episodes. I therefore expect that **the place matters**.

## 7. Use for the training study

- The training study asks whether "on top of" misleads the robot less when several tasks share it. There the phrase always stands in the command.
- If the place matters, the conclusion of the training study holds only for **phrases in the command**.
- If the phrase also acts in the clause, the conclusion can be wider, and words about somebody else's action could also mislead the robot.
- The sentences, tests and criteria of the training study are **not changed**.

## 8. Limitations

- There is one phrase, one policy and one scene, and the models are the 20 in which the effect was first seen.
- The clause speaks of objects that are not in the scene, such as a cup and a shelf. If the phrase has no effect there, the reason may be that it is outside the command, or that it goes with unfamiliar objects. **This test cannot separate the two.** The conclusion is therefore worded as "in a clause about somebody else's action" and not as a general statement about position.
- Some sentences are not quite natural, such as "on top of the rack". The tasks are reported separately.
