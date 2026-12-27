# A Check Before the Robot Acts: Can It Tell That It Will Perform the Wrong Task? Protocol and Predictions

25 December 2026. The main test has not been run. Section 2 is an exploratory look at data that were already analysed, and is not a test.

## 1. Question

A person has given an instruction and the robot has not moved yet. **Can we predict that it will perform another task?** If the risk is high, the robot asks the person first. Otherwise it acts.

- The robot **does not know** which task the person intended. It knows only the sentence, the current image and the training instructions.
- "Performs another task" and "completes nothing" are kept apart. The first is harmful, and the second is mostly harmless.

## 2. Exploratory look at the saved data

VLA-Adapter was run on 3,888 paraphrases of LIBERO-Para with five initial states each. It succeeded in 46% of the episodes, **performed another task in 19%**, and completed nothing in 35%.

### 2.1 The earlier values cannot be used directly

The AUC values I reported earlier (0.88–0.97) were computed by comparing a sentence with its **correct task**. In real use the correct task is unknown, so these scores are not available before acting. With only the information that is available, the results are:

| Signal | AUC, another task against success | AUC, another task against nothing completed | Executed directly, with at most 5% wrong-task executions |
|---|---|---|---|
| Similarity of the sentence to the training instructions (TF-IDF) | 0.78 | 0.65 | 52% |
| Distance of the first action chunk from the ten training tasks | 0.84 | 0.60 | 56% |
| Disagreement between the task suggested by the text and by the first chunk | 0.76 | 0.59 | 32% |
| Similarity of the first chunk to the one with an empty instruction (idea of Jang et al.) | 0.76 | 0.61 | 48% |
| Three signals combined | 0.85 | 0.63 | 58% |

An AUC of 0.5 is chance and 1 is perfect. "At most 5%" means that, of all requests, no more than 5% are executed directly and end in another task.

- **The signals show that something may go wrong, but hardly what will go wrong.** The values in the third column are only about 0.6.
- **A threshold is not reliable for a new task.** When it is set on nine tasks and applied to the tenth, the rate of wrong-task executions reaches 14–17% in the worst case, instead of 5%.

### 2.2 A simple alternative

Instead of checking, the sentence can first be **translated into one of the training instructions**, which is then executed:

| Method | Executed directly | Wrong, as a share of all requests |
|---|---|---|
| Qwen2.5-7B chooses one of the ten tasks, and the robot asks if there is no single choice | 82% | 2.2% (wrong instruction chosen) |
| Best check in the table above | 58% | 4.9% (another task performed) |

- On this dataset, **translation is clearly better than the check**. The two error rates are not measured in exactly the same way, because the translated instructions have not been executed here.
- The comparison favours translation. Qwen saw the complete list of tasks, its prompt contained a hint about the vocabulary of this scene, and every sentence refers to a trained task.
- I will therefore not claim that a check is the best solution. Its value is to show how much can be known before acting, and whether errors can still be noticed when translation is not available or is wrong.

## 3. Method to be tested

There are four signals. All of them need only forward passes, and nothing is executed.

1. **Consistency under rewriting (the new part).** A local Qwen2.5-7B rewrites the person's sentence five times. The check is whether the first chunks of the original sentence and of the five rewrites point to the same task.
2. **Familiarity of the sentence:** its similarity to the closest training instruction.
3. **Familiarity of the action:** the distance of the first chunk from the closest training task.
4. **Agreement of text and action:** whether the task closest to the sentence is also the task that the first chunk points to.

A first chunk "points to" the task whose training instruction gives the most similar first chunk on the same image.

**Rules for rewriting.** Qwen sees only the person's sentence. It does not see the list of tasks or the correct task. The prompt is fixed before any result is seen. A person checks 100 random rewrites for changes of meaning.

**One score.** Each signal is replaced by its rank, and the ranks are averaged. The signals to include are chosen only on the VLA-Adapter data, leaving out one task at a time. The choice is not changed afterwards.

## 4. Comparisons

- Always execute, and ask at random.
- Each single signal of Section 2.1, including TF-IDF.
- The gate of Jang et al., with their own rule for the threshold.
- The score of arXiv 2610.29730, reimplemented from the formula in the paper.
- **Translation:** Qwen chooses among the training instructions. Its prompt contains only the list of tasks, without a hint about the vocabulary.
- Translation with the check: the robot asks if there is no single choice or if the check raises an alarm.

## 5. Data

| Data | Use |
|---|---|
| VLA-Adapter on LIBERO-Para (already seen) | only for choosing the signals and fixing the rules |
| **MiniVLA in six LIBERO-90 scenes, 31 tasks × 60 sentences × 5 states** (not yet run) | **main test** |

The MiniVLA episodes are already planned for the second setting. The check adds no episodes, only the first chunks of the rewritten sentences. The outcomes of these sentences will not be looked at before the rules are fixed.

## 6. Main test

**Main question:** is the score chosen in Section 3 better than the best single simple signal? This single signal is also chosen beforehand on the VLA-Adapter data. According to the present results, it is the familiarity of the action.

- **Measure:** a risk–coverage curve. The horizontal axis is the share of requests that are executed directly, and the vertical axis is the share of these that end in another task. The area under the curve is compared, and a smaller area is better.
- The unit is the task (31 tasks), with a two-sided Wilcoxon test.
- The hypothesis is supported if the area is smaller and p is below 0.05.
- If fewer than 100 episodes end in another task, or if these episodes come from fewer than ten tasks, the result is "undecided".

**Threshold (secondary result).** The target is that at most 5% of all requests end in another task. The results for 10% are also reported.

- Half of the sentences of each task set the threshold, and the other half test it. I use conformal risk control with the sentence as the unit, not the episode.
- In a harder version, five scenes set the threshold and the sixth tests it. The theoretical guarantee does not hold in this case, so only the observed error rate is reported.

**Also reported:**

- How often the robot asks although it would have succeeded. Ambiguous sentences are listed separately, because asking is correct for them.
- Separate AUC values for "another task" and "nothing completed".
- **Consistent errors:** how often all rewrites point to the same task, but the robot still performs a wrong one.

## 7. Predictions

| Statement | Prediction | Confidence |
|---|---|---|
| Consistency under rewriting is chosen for the score on VLA-Adapter | yes | 60% |
| The main test is supported on MiniVLA | yes | 35% |
| All signals separate "another task" from "nothing completed" with an AUC below 0.70 | yes | 75% |
| Same tasks, new sentences: at most 6% wrong-task executions (target 5%) | yes | 85% |
| New scene: more than 5% in at least one scene | yes | 80% |
| Translation is better than the check: more requests executed, with no more errors | yes | 80% |

The confidence in the main test is only 35%, for two reasons. The action signal is already fairly good. In addition, in 35% of the saved episodes that ended in another task, the first chunk still pointed to the correct task. Such errors are hard to see before the robot moves.

## 8. Interpretation

| Result | Meaning |
|---|---|
| The main test is supported | rewriting, or the combination of signals, gives additional information before acting |
| It is not supported, but single signals work | simple signals are sufficient, and a more complex method is not needed |
| All signals are close to chance | the errors arise only after the robot has started, so monitoring during execution is needed |
| Translation is always better | the practical advice is to translate the sentence into a training instruction first, with the check only as an addition |

## 9. Cost

- The rewrites (for 3,888 sentences of LIBERO-Para and 1,860 sentences for MiniVLA) are generated on my own computer.
- The additional first chunks are about 97,000 and 46,500 forward passes, without simulation. Their speed has not been measured. I will time 200 of them first.
- Order: the phrase test first, then the VLA-Adapter part, then the MiniVLA episodes.

## 10. Limitations

- Every sentence refers to a trained task. How the check behaves with a request for a completely new task remains open.
- Asking is only simulated: I count the questions, but no person answers them.
- The training instructions must be known.
- The MiniVLA test sentences are planned to be written by the same Qwen model, which may favour both rewriting and translation there. In the revised LIBERO-90 protocol, I will consider a different model for one of these steps.
- Failure detection, conformal prediction and asking for help already exist for robots. The contribution would be limited to one point: for paraphrased instructions, predicting before acting that another task will be performed, separately from failures in which nothing is completed. I will search the literature again before writing this in the thesis.
