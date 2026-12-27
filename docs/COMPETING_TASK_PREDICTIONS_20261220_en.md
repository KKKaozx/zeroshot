# Prediction Test on VLA-Adapter: Protocol and Written Predictions

20 December 2026. Written before the run. No margin to a competing instruction has been computed for any paraphrase, and no LIBERO-Para episode has been run.

## 1. Question

When a paraphrase makes the policy fail, where does the failure arise?

- **Retrieval explanation:** in the language representation, the paraphrase already lies closer to another training instruction, and the policy performs that task.
- **GSR explanation (arXiv 2608.02497):** the language representation still identifies the correct task, and the failure appears only after fusion with the image, when the action module uses it.

## 2. Where the margin is measured

The margin is the similarity to the own original instruction minus the similarity to the nearest original instruction of another task. A negative margin means that another task is closer.

| Place | Representation | Image used |
|---|---|---|
| A. Text | TF-IDF over words; character trigrams (as in Li et al.) as a second version | No |
| B. Language | Qwen backbone of VLA-Adapter given the instruction only; mean of the instruction tokens, last layer | No |
| C. Language with image | The same tokens when the first image is also given | Yes |
| D. Fused | The 64 action-query vectors passed to the action module, last layer | Yes |
| E. Action | The first predicted chunk of eight actions (the quantity behind the 67.5% in GSR) | Yes |

D is the only route by which the instruction can reach the action module in this model. I checked this with one image and two original instructions: the image vectors passed to the action module are identical in all 25 layers, and only the 64 query vectors change.

For B to E, the mean over the ten original instructions is subtracted before the cosine similarity is taken. C to E are computed on the first frame of each of the five initial states and averaged, so every margin is available before the rollout. The last layer is the main analysis; other layers are supplementary.

## 3. Predictions at each place

AUC is the area under the ROC curve for failure.

| Place | Retrieval explanation | GSR explanation | My own expectation |
|---|---|---|---|
| A. Text | No strict claim; margins tend to be smaller for failures | Margin positive, weakly related to failure | Negative for fewer than 20% of paraphrases; AUC 0.55–0.65 |
| B. Language | **Margin already predicts failure, and the nearest task is the one performed** | **Margin stays positive and is weakly related to failure** | AUC 0.60–0.70; positive for most failures |
| C. Language with image | As B | Still positive, but smaller than at B | Close to B or slightly better |
| D. Fused | As B, with no clear gain | **Margin turns negative here, and the AUC is clearly higher than at B** | AUC 0.75–0.85 |
| E. Action | As D | As D; nearest to the own task in about two thirds of cases | Nearest to the own task in 60–75% of cases |

The fused representation is closer to the action, so a good prediction at D alone supports neither explanation. The test is whether B already predicts, and how much is gained from B to D.

**Decision rule, fixed now**

- The retrieval explanation is supported if all three hold: the AUC at B is at least 0.70 with a lower confidence limit above 0.5; the margin at B is negative in at least half of the failures in which another task is performed; and B names the performed task more often than TF-IDF does.
- The GSR explanation is supported if both hold: the margin at B is positive in at least 90% of the failures; and the AUC at D exceeds that at B by at least 0.10, with a confidence interval for the difference that excludes zero.
- Any other result is reported as neither explanation holding fully, for example if B predicts failure although its margin is mostly positive.
- If B and C lead to different conclusions, I report the disagreement.

## 4. What I expect overall

1. The result will be closer to the GSR explanation, with some predictive value before fusion. Li et al. find the correct task for 95.5% of their paraphrases by character trigrams, while VLA-Adapter fails on about 54% of LIBERO-Para. The two paraphrase sets differ, but most failures are unlikely to come from the text being closer to another task.
2. Success over all paraphrases is 40–52% (46.3% in LIBERO-Para, 46.8% in GSR).
3. Another Goal task is completed in 20–50% of the failed paraphrases.
4. The most frequent confusion is wine bottle on the cabinet → wine bottle on the rack. I also expect bowl on the stove → bowl on the cabinet, when the wording contains "on top of", and bowl on the cabinet → bowl on the plate.
5. Top-1 accuracy for the performed task among the nine other tasks (chance 11%) is 45–60% for TF-IDF, 45–60% at B and 65–80% at D.
6. The paraphrase distance of PRIDE reaches an AUC of 0.60–0.70. The margin at D improves on it; the margin at B adds little.
7. Without the two wine bottle tasks all values fall, but D stays above B.

**What I had already seen:** the results and videos of our own 50 held-out paraphrases on VLA-Adapter, including the wine bottle pair; the confusion table of CoBoVLA; and the numbers of GSR and Li et al. Items 2 and 4 are therefore not blind.

## 5. Run

- **Model:** the released VLA-Adapter LIBERO-Goal-Pro checkpoint used in the thesis.
- **Instructions:** all 4,092 LIBERO-Para paraphrases and the ten original instructions.
- **States:** official initial states 0–4 for every instruction, which gives 20,510 episodes of at most 300 steps. The policy output is deterministic.
- **Log:** the goal conditions of all ten tasks at every step, and which objects are moved. Before the run I check that no goal condition already holds in an initial state.

**Two outcomes per paraphrase**

1. **Failure:** at least three of the five episodes fail. The analysis is repeated with at least one failure and with five failures.
2. **Performed task:** the first other task completed in a failed episode; over the five states, the most frequent one, with ties going to the earliest completion. Failures in which no task is completed are divided into correct object moved, wrong object moved and nothing moved.

## 6. Statistics

- The unit is the paraphrase. The original instructions on the same five states are the baseline.
- **Failure:** AUC with confidence intervals from a bootstrap that resamples whole tasks. The AUC within each task is also reported, because a pooled AUC can reflect differences in task difficulty.
- **Performed task:** top-1 accuracy against chance, TF-IDF, and always naming the most frequent wrong task in the other nine tasks.
- The margin itself is not fitted. Logistic regressions with PRIDE alone and with PRIDE plus the margin are fitted on nine tasks and tested on the tenth.
- One table contains PRIDE, similarity to the own instruction, text similarity and the margin at each place, with and without the two wine bottle tasks.
- With ten tasks the intervals will be wide. If an interval includes a threshold of the decision rule, the result is reported as undecided.
- Some paraphrases are ambiguous, for example "vessel" for the wine bottle. I list them before the run. The main analysis keeps them and a second analysis removes them.
- I do not analyse the predictors, or change these rules, until all five states are complete.
