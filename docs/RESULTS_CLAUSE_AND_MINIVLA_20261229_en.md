# Results: Clause Test and First Parts of the MiniVLA Test

29 December 2026. All analysis programs were fixed before any result was read, and each was run once. The main numbers were recalculated from the raw files with separate code and agree. Analyses marked as exploratory were made after the results were seen.

## 1. Clause test: does "on top of" act inside a clause about somebody else?

**Set-up.** The protocol was followed as written: 20 LIBERO-Goal models of our own policy, 90 sentences, 18,000 episodes, no training. The second and third versions contain exactly the same words:

- **Control:** While I put the cup onto the shelf, now put the bowl onto the plate
- **Phrase in the clause:** While I put the cup on top of the shelf, now put the bowl onto the plate
- **Phrase in the command:** While I put the cup onto the shelf, now put the bowl on top of the plate

**Ten models trained without augmentation (main analysis)**

| Version | Cabinet task performed | Instructed task performed |
|---|---|---|
| Control | 1.1% | 32.5% |
| Phrase in the clause | **18.7%** | 15.2% |
| Phrase in the command | **36.0%** | 9.2% |

The seed is the unit (ten paired seeds, exact two-sided Wilcoxon signed-rank test). Tests 1 and 2 are corrected together with the method of Holm. A test is supported if the difference is at least 5 points and the corrected p-value is below 0.05; the first step needs at least 10 points.

| Comparison | Difference (points) | 95% interval | Range over seeds | p | Result |
|---|---|---|---|---|---|
| First step: command − control | +34.9 | 20.0 to 49.9 | 2 to 58 | 0.002 | passed |
| Test 1: clause − control | **+17.6** | 7.1 to 28.0 | 0 to 49 | 0.004 (Holm) | supported |
| Test 2: command − clause | **+17.4** | 8.6 to 26.1 | 2 to 33 | 0.004 (Holm) | supported |

**Conclusion by the table in the protocol:** the phrase also acts on its own, but it acts more strongly inside the command.

- **Test 1:** the difference is positive in nine of the ten seeds and zero in one (seed 47). In this seed the phrase has almost no effect in the command either (2 points).
- **Test 2:** the difference is positive in all ten seeds.
- **Order:** the direction is the same when the clause comes first (+19.1 and +13.7 for tests 1 and 2) and when it follows the command (+16.0 and +21.0).
- **Tasks and clauses:** the direction is the same in all three tasks and for all five clauses. The effect is largest for the bowl on the stove (0.4%, 33.3% and 47.1% for control, clause and command).
- **Without a clause,** the earlier phrase test gave 36.2% with the phrase and 1.0% with "onto". Adding a clause has therefore changed little by itself.

**Ten models trained with paraphrase augmentation (secondary analysis).** The shares are 1.9%, 13.8% and 26.3%. Both tests are supported here as well (+11.9 and +12.5 points, both p = 0.004 after correction).

**Predictions.** All predictions below were written before the run. They were not blind, because the results of the phrase test were already known.

| Prediction | Confidence | Result |
|---|---|---|
| The phrase in the command still misleads the robot | 95% | right |
| This difference is 15–40 points | – | right (34.9) |
| Test 1 is not supported | 75% | **wrong** |
| This difference is 0–5 points | – | **wrong** (17.6) |
| Test 2 is supported | 90% | right |
| The effect in the clause can be said to disappear | 65% | **wrong** |
| With augmentation, test 2 has the same direction | 85% | right |

**Does whole-sentence similarity (CLIP text features) explain this? (exploratory)**

- **It does not explain the effect of the place.** In 29 of the 30 pairs of sentences with the same words, the cabinet task is performed more often when the phrase is in the command. In 15 of these 30 pairs, the clause sentence is at least as close to the cabinet task as the command sentence, and 14 of the 15 still show this direction.
- **It cannot be fully excluded for the effect in the clause.** Of the 30 clause sentences, 23 are closest to the cabinet task. The other seven, however, lead to the cabinet almost as often (18.0% against 18.9%).

**What follows**

- The policy does not respond only to the command. The phrase changes what it does even in a clause that has nothing to do with the task.
- In the phrase test, three other phrases had no effect inside an added clause, whereas "on top of" does. Its place in the command is therefore not enough to explain why it is special. One remaining possibility is that the cabinet task uses the same object and the same kind of movement and differs only in the destination. This has not been tested.
- The protocol of the training study is unchanged. Its sentences contain the phrase only in the command, so its conclusion will be limited to that case.

**Limits.** One phrase, one policy and one scene; the same 20 models in which the effect was found; the objects in the clauses are not in the scene.

## 2. MiniVLA: first parts

Parts N, A and B are complete (5,995 episodes). Part C, the general paraphrases with the main test, has not been run. Four of the six scenes have a default task: Kitchen 4 (bowl in the bottom drawer), Kitchen 5 (bowl in the top drawer), Kitchen 9 (turn on the stove) and Living room 2 (milk in the basket).

**"On top of": a large effect, but in one task only**

| Sentence | Bowl placed on the cabinet |
|---|---|
| put the black bowl onto the plate (Kitchen 5) | 0/75 |
| put the black bowl **on top of** the plate (Kitchen 5) | **74/75** |
| put the wine bottle onto the wine rack (Kitchen 4) | 0/75 |
| put the wine bottle on top of the wine rack (Kitchen 4) | 0/75 |

- Over both tasks, the difference is 49.3 points (p = 0.0001 after correction), which meets the criterion.
- The whole effect comes from the bowl. The 15 pairs of sentences differ only in their opening, so the p-value does not show that the effect extends to other tasks.
- The cabinet is not the default task of this scene, so a return to the default task cannot explain the result.
- "Close the" has no effect (0/175 against 0/175).

**Which other task is performed when nouns are replaced (part A, secondary)**

- In the four scenes with a default task, 74% of the wrong tasks that are completed are the default task. Sentences of the default task itself are left out.
- When the closest task is not the default task, 30.3% of the failed episodes end in the default task and 6.2% in the closest task. Averaged over tasks, the difference is 14.7 points of all episodes (interval 9.1 to 19.1, p = 0.002). This agrees with VLA-Adapter.

**Do the nouns that remain decide whether the default task is performed? Not supported**

- Both tests of this question pass on their own (p = 0.031 and p = 0.010).
- The protocol corrects the three questions together. The p-value of the question about sentences with a single known noun is 0.060. The corrected p-value of the present question is therefore at least 0.063, whatever part C shows.
- This is an oversight in the design. Only 6 tasks could be compared, not the 9–13 that were expected. With 6 tasks the smallest possible p-value is 0.031, which cannot stay below 0.05 after the correction. The thesis will report this as it is.
