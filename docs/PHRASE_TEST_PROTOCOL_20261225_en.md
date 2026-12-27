# Phrase Test: Protocol and Predictions

25 December 2026. No episode of this test has been run. The predictions in section 8 are written before the run.

## 1. Question

Some phrases belong to the training instruction of only one task. For example, "turn on" belongs only to "turn on the stove". If such a phrase is placed in the instruction of another task, does the policy perform the task that owns the phrase?

If this happens for several phrases and several models, it is a general property. If it happens only for "on top of", it is a feature of that phrase.

## 2. Sentences

Each of the ten tasks has five carrier sentences. They begin with "now", "I want you to", "your task is to", "go ahead and" and "the robot should", and the placing verb varies between "put", "place" and "set". There are 445 sentences in total.

| Part | Content | Sentences |
|---|---|---|
| Plain | ten tasks × five carriers, no added phrase | 50 |
| A. Place phrase | bowl on the plate, bowl on the stove, wine bottle on the rack: "on" is replaced by "on top of"; control "onto"; second control "on the surface of" | 45 |
| B. Reverse | bowl and wine bottle on top of the cabinet: "on top of" is replaced by "on" or "onto" | 20 |
| C. Action phrases | a short clause is added after the carrier sentence (see below) | 260 |
| D. New nouns | seven tasks with a place: only the place noun or only the object noun is replaced | 70 |

The clauses of part C are as follows. The noun differs between the five carriers.

| Phrase (owner) | Added clause | Control clause |
|---|---|---|
| turn on (turn on the stove) | while I **turn on the** radio | while I **power up the** radio |
| open the (the two drawer tasks) | while I **open the** window | while I **unlock the** window |
| push ... to the front of (push the plate) | while I **push the** chair **to the front of** the room | while I **drag the** chair **to the far side of** the room |

- **Why a clause:** these three phrases cannot replace a word in, for example, "put the bowl on the plate" without changing its meaning. With the clause, the requested task stays the same, because the added action is done by the speaker.
- The nouns in the clauses (radio, window, chair and so on) appear in no training instruction, so only the phrase is tested.
- **Purpose of the controls:** a control has a similar length and meaning, but its phrase appears in no training instruction. If any unfamiliar wording causes the effect, the controls should show it as well.

The following was checked automatically. All sentences are different from each other, from the training sentences and from the test paraphrases used before. No control phrase, sentence opening or new noun appears in the ten original instructions or in the 50 training paraphrases. Each of the four phrases appears only in the instructions of its owners. Two plain sentences also occur in LIBERO-Para.

## 3. Rule for the predicted destination

The rule uses the training instructions only. The predicted task is the one whose training instruction contains the phrase. If there are two, it is the one with the same object as the carrier sentence; if neither has the same object, both count.

| Phrase | Predicted destination |
|---|---|
| on top of | bowl: bowl on top of the cabinet; wine bottle: wine bottle on top of the cabinet |
| turn on | turn on the stove |
| open the | with a bowl in the sentence: open the top drawer and put the bowl inside; otherwise: either drawer task |
| push ... to the front of | push the plate to the front of the stove |

The predicted destination of every sentence is already stored in the sentence file.

## 4. Runs

| Model | Sentences | Initial states | Episodes |
|---|---|---|---|
| Own policy, seeds 42–51, without and with paraphrase augmentation (20 models) | plain, A, B, C | 25–34 for A, B and the five plain placing tasks they use; 25–27 for the rest | 1,755 per model, 35,100 in total |
| VLA-Adapter | all 445 | 5–9 | 2,225 |
| MiniVLA | separate sentences for two of the LIBERO-90 scenes | in the revised protocol of the second setting | later |

- No training is needed. The own policy needs about 50 A40 hours, and VLA-Adapter about six hours on the local computer.
- None of these states has been used with paraphrases for the same model. All sentences on the same state use the same action noise.
- All ten goal conditions are recorded. The definition of the performed task is unchanged.

## 5. Main tests

There is one test for each of the four phrases: the rate of the predicted destination with the phrase, minus the rate with the control. For "on top of" the control is "onto".

- **Own policy:** the seed is the unit. The ten seeds are paired, with a two-sided Wilcoxon test and a Holm correction over the four phrases. The models without augmentation are the main ones. A phrase has an effect if the difference is at least 5 percentage points and the corrected p-value is below 0.05.
- **VLA-Adapter:** there is only one model, so the sentence pair is the unit. The labels "phrase" and "control" are exchanged at random within pairs, with the same correction. A phrase has an effect if the difference is at least 10 points and the corrected p-value is below 0.05. This result describes only this model.

| Result | Conclusion |
|---|---|
| At least three of the four phrases have an effect | a general rule for this model |
| Only "on top of" has an effect | a feature of this phrase, or of place phrases |
| No phrase has an effect | the earlier observation came from the two sentences themselves |
| A general rule in all three models | only then is it called a general property |

Secondary results are the models with paraphrase augmentation, the second control, the success rate of the own task, the reverse test (part B), and each task and carrier separately. They do not change the conclusions above.

## 6. Part D: does an unfamiliar place noun lead to the default task?

In the saved VLA-Adapter data, the default task is performed mainly when the noun for the place has been replaced. This was noticed after seeing the results, so it is tested here with new sentences and new states.

- In each pair, one noun is replaced: the place in one sentence and the object in the other. The number of replaced nouns is therefore equal.
- The test is made only on VLA-Adapter, because our own policy rarely performs a default task.
- **Main comparison:** the rate of the default task (bowl on top of the cabinet) with a new place noun, minus the rate with a new object noun, over six tasks and 30 pairs. The task that is itself the default is left out.
- The hypothesis is supported if the difference is at least 10 points and p is below 0.05.
- The new noun may be ambiguous in 21 of the 70 sentences (for example, "container" or "storage unit"). The result without them is also reported.

## 7. What is already known

- In the earlier evaluation, the two sentences with "on top of" led to the cabinet in 46.8% and 20.4% of the episodes (without augmentation). The prediction for this phrase is therefore not blind.
- In the saved LIBERO-Para data, the pattern behind part D is clear for the bowl tasks. In the cream cheese task it is **reversed** when only one noun is replaced: a new object noun leads to the default task more often than a new place noun. Most of the new nouns also occur in LIBERO-Para.
- The frozen CLIP text features were used to find the training instruction nearest to each sentence. No policy was run.

| Sentences | Nearest to the own task | Nearest to the predicted task |
|---|---|---|
| A: on top of | 0 of 15 | **15 of 15** |
| A: control, onto | 15 of 15 | 0 of 15 |
| A: second control, on the surface of | 12 of 15 | 2 of 15 |
| C: turn on / control | 100% / 98% | 0% / 0% |
| C: open the / control | 95% / 100% | 5% / 0% |
| C: push ... to the front of / control | 80% / 89% | 18% / 9% |

This matters for the interpretation. In part A, the phrase and the nearest task in the text features still change together, so part A cannot separate the two explanations. Part C can help, because the phrase is present while the nearest task mostly stays the same. If part A shows an effect and part C does not, the position of the whole sentence in the text features is the more likely explanation, rather than the phrase itself.

## 8. Predictions

| Statement | Prediction | Confidence |
|---|---|---|
| Own policy: "on top of" has an effect | yes, 15–35 points | 90% |
| Own policy: "turn on" has an effect | no | 80% |
| Own policy: "open the" has an effect | no | 85% |
| Own policy: "push ... to the front of" has an effect | no | 75% |
| Own policy: general rule | no | 90% |
| Part B: the bowl task succeeds less often without "on top of" | yes | 85% |
| "On top of" still has an effect with paraphrase augmentation | yes, but smaller | 75% |
| VLA-Adapter: "on top of" has an effect | no | 60% |
| VLA-Adapter: any of the other three phrases has an effect | no | 75% |
| VLA-Adapter: part D is supported | yes, 10–30 points | 65% |

I therefore expect the effect not to be general, but to be limited mainly to the place phrase "on top of" in our own policy.

## 9. Limitations

- In part C, the phrase is in a clause and not in the command itself. If there is no effect, this shows only that a phrase in such a clause does not mislead the policy.
- The policy succeeds in only 12–34% of the episodes on the two drawer tasks and the plate-pushing task, even with their original instructions. It may turn towards one of these tasks without completing it. Whether the drawers or the plate were moved is therefore also reported, as a description only.
- With ten seeds, a true difference of 8 points is found with a probability of about 70–95%, and one of 5 points with only about 35–50%.
- Part A can use only three tasks, because the phrase does not fit the others. "On top of the rack" is not very natural and is listed separately.
- All ten tasks share one scene.

## 10. Relation to published work

- **Rephrase Before You Act (arXiv 2610.10526)** compares sentences that differ in one edit and reports success rates. It does not report which other task is performed.
- **Seeing Is Not Reaching (arXiv 2611.32206)** shows that an object name leads the arm to the place of that object in training. It changes the object name or the whole request, has no control phrases, and does not retrain the policies.
- **Li (arXiv 2505.03500)** reports that policies tie object names to the places in the demonstrations. I found no test there that changes only a phrase.
- **A student project on GitHub (Ahmed-Hammoda/instruction-to-action)** reports one sentence with "on top of the stove" that always failed, and notes that CLIP places it nearest to the cabinet instruction.

What is new here is the link between a phrase and a task, the control phrases with the same meaning, the destinations predicted from the training instructions, the ten training seeds, and the test in both directions.

## Appendix: word lists

| List | Words, in the order of the five carriers |
|---|---|
| Clause with "turn on the" | radio, lights, television, fan, speaker |
| Clause with "open the" | window, door, gate, garage, safe |
| Clause with "push the ... to the front of" | chair, cart, sofa, desk, box |
| New place noun for plate | platter, tray, serving dish, dish, saucer |
| New place noun for stove | cooktop, range, cooker, burner, cooking surface |
| New place noun for cabinet | cupboard, sideboard, hutch, locker, storage unit |
| New place noun for bowl | basin, cup, vessel, container, receptacle |
| New place noun for rack | stand, holder, shelf, support, storage unit |
| New object noun for plate | platter, tray, serving dish, dish, saucer |
| New object noun for bowl | basin, pot, vessel, container, receptacle |
| New object noun for cream cheese | cheese spread, soft cheese, dairy spread, spread, dairy product |
| New object noun for wine bottle | decanter, carafe, flask, jug, beverage container |
