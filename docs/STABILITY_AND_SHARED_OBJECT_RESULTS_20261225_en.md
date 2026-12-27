# Stability of the Default Tasks, and Destinations of Failed Paraphrases in VLA-Adapter

25 December 2026. Both analyses use saved data. The rules and predictions of part 2 were fixed before the results were seen. Section 2.4 contains observations made after seeing the results.

## 1. Is the default task of each seed stable?

The 500 episodes with an empty instruction were divided by initial state into two halves of 250 episodes. "Same" means that the most frequent task is the same in both halves.

| Training | Seed | Default task | States 0–24 | States 25–49 | Same? |
|---|---|---|---|---|---|
| Without augmentation | 44 | bowl on cabinet | bowl on cabinet, 51 of 54 | bowl on cabinet, 54 of 57 | yes |
| | 48 | bowl on stove | bowl on stove, 25 of 34 | bowl on stove, 27 of 37 | yes |
| | 50 | bowl on cabinet | middle drawer, 7 of 11 | bowl on cabinet, 6 of 8 | no |
| | 51 | wine bottle on cabinet | wine bottle on rack, 63 of 123 | wine bottle on cabinet, 81 of 137 | no |
| With paraphrases | 42 | bowl on cabinet | bowl on cabinet, 9 of 11 | bowl on cabinet, 5 of 8 | yes, few episodes |
| | 44 | bowl on cabinet | bowl on cabinet, 13 of 14 | bowl on cabinet, 22 of 24 | yes |
| | 46 | middle drawer | middle drawer, 14 of 18 | middle drawer, 14 of 21 | yes |
| | 47 | bowl on plate | three tasks with 5 of 15 each | bowl on plate, 9 of 19 | no |
| | 48 | bowl on cabinet | bowl on cabinet, 40 of 51 | bowl on cabinet, 48 of 59 | yes |
| | 50 | bowl on cabinet | bowl on cabinet, 22 of 22 | bowl on cabinet, 33 of 34 | yes |
| | 51 | turn on stove | turn on stove, 22 of 39 | turn on stove, 10 of 18 | yes |

- The most frequent task is the same in 8 of the 11 models that have a default task.
- The distribution of completed tasks is specific to the seed. The similarity between the two halves is 0.89 without augmentation and 0.91 with it for the same seed, against 0.36 and 0.34 for different seeds (permutation p = 0.0001 in both cases).
- The seed test was repeated with defaults taken only from states 25–49. The seeds that keep a default with augmentation are all stable ones.

| Training | Seeds with a default | To the own default | To the defaults of other seeds | p |
|---|---|---|---|---|
| Without augmentation | 3 | 23.0% | 40.0% | 0.51 |
| With paraphrases | 5 | 45.5% | 52.8% | 0.80 |

**Conclusion:** the seed test does not measure only noise. With augmentation, the result with stable seeds is still "not supported". Without augmentation, only two seeds are stable, so this half of the test cannot decide the question. The two halves come from the same trained model, so this check says nothing about retraining.

## 2. Do failed paraphrases go to a task with the same object or place?

### 2.1 Correction

The first run of this analysis was invalid. The program read the wrong field: the number of episodes with another task, instead of the task itself. The error was found because the destinations did not match the table of 22 December. Only this field was corrected, and two checks were added. The rules, tests and predictions were not changed. The destinations and the counts of test 2 were then recomputed from the raw episodes and agree.

### 2.2 Tests fixed in advance

"Object" is what the task moves, and "place" is where it is put. Tests 2 and 3 use the paraphrases in which both the action and the object expressions vary, and compare sentences of the same task whose place noun is equally kept or replaced.

| Test | Result | Verdict | Prediction |
|---|---|---|---|
| 1. The destination shares the object or the place more often than the task totals alone would give | 57.4% against 49.9% expected, p = 0.11 | not supported | not supported |
| 2. Wine bottle tasks: with the words "wine bottle" kept, the other wine bottle task is performed more often | 15 of 21 kept, 17 of 109 replaced; adjusted difference 49 points (21 to 75), p = 0.0002 | supported | supported, about 25 points |
| 3. Bowl tasks (drawer, plate, stove): with the word "bowl" kept, the default task is performed more often | 41 of 169 kept, 204 of 410 replaced; adjusted difference 8 points (−8 to 24), p = 0.17 | undecided | lower by 5–15 points; this was wrong |

- The destinations of each task were already known from 22 December, so test 1 is not a real prediction. Tests 2 and 3 are.
- If all nine other tasks were equally likely, the expected share in test 1 would be only 21%. This comparison is misleading, because the default task itself moves a bowl.
- Test 2 rests on 21 sentences with the name kept, and 12 of them also keep the place noun. When exactly one of the two nouns is kept (9 and 23 sentences), the difference has the opposite sign (−17 points). The effect can therefore not be assigned to the object name alone.
- Your explanation, that a recognised bowl is taken to a default place, is neither supported nor rejected by test 3.

### 2.3 Failures with the object expression preserved

This table was planned in advance as a description, without a verdict.

| Paraphrases | Sentences | Failed | Another task performed | Of these, the default task |
|---|---|---|---|---|
| Only the action expression changed | 816 | 221 (27%) | 53 | **5 (9%)** |
| Only the nouns changed | 228 | 54 (24%) | 18 | **15 (83%)** |
| Both changed | 2,844 | 1,808 (64%) | 668 | **534 (80%)** |

Five tasks have another task with the same object. Among their action-only paraphrases, 28 of the 31 that led to another task led to one with the same object. However, 24 of these 28 come from a single task (wine bottle on the cabinet, performed as wine bottle on the rack), so this is not yet a general result.

### 2.4 Observations made after seeing the results

**The default task is performed mainly when the noun for the place has been replaced.** The table shows failed paraphrases in which both expressions were changed.

| Tasks | Place noun kept: default task | Place noun replaced: default task |
|---|---|---|
| Three bowl tasks | 11 of 132 (8%) | **234 of 447 (52%)** |
| Cream cheese in the bowl | 17 of 82 (21%) | 114 of 180 (63%) |
| Two wine bottle tasks | 15 of 94 (16%) | 76 of 324 (23%) |

- For "put the bowl on the plate", 117 of the 168 sentences with "platter", "tray" or "serving dish" lead to the cabinet, against 3 of the 131 sentences that keep the word "plate".
- In the cream cheese task, replacing the object noun has an equally large effect. In the drawer task, the difference is small.

**When the nouns are unchanged, a failure usually leads to a similar task and not to the default.** The wine bottle goes to the rack instead of the cabinet (24 of 25 sentences), and the bowl is put on the stove instead of the plate being pushed to its front (16 of 17).

**Hypothesis:** VLA-Adapter may fail in two different ways. With familiar nouns in an unfamiliar sentence, it performs a similar task. With an unfamiliar noun, especially for the place, it performs the default task. This could explain why the nearest-task and the default-task explanations each describe only part of the failures.

This is not a conclusion. It was noticed after seeing the results and comes from one model; the second pattern comes mainly from two tasks. Sentences with new nouns are also further from the original instruction, and the distance has not been separated here. Part D of the phrase test examines the first pattern with new sentences.
