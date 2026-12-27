# Prediction Test on VLA-Adapter: Protocol and Written Predictions, Version 2

20 December 2026. This version replaces the first one. It was written before any margin, classifier or other predictor was computed for a paraphrase. Section 8 lists the changes.

## 1. Question

When a paraphrase makes the policy fail, where does the failure arise?

- **Retrieval explanation:** in the language representation, the paraphrase already lies closer to another training instruction, and the policy performs that task.
- **Late-failure explanation (my own reading of GSR, arXiv 2608.02497):** the language representation still identifies the correct task, and the failure appears after the instruction is combined with the image.

GSR itself makes no claim about the language representation without the image.

**What is already published.** GSR replaces the Qwen feature entering the final action block with that of the original instruction and raises success from 60% to 96%. A good prediction at place D below is therefore expected and is not new. GSR also shows that a fixed dummy image raises success on LIBERO-Para from 46.8% to 61.6%, so the image is part of the cause. Its main text measures the preserved task on predicted actions. Its Appendix D applies the same retrieval measure to internal features by layer (Figure 7), as averages over cases built on 100 first-frame observations.

**What this test adds.** It compares B with C and D for each paraphrase, relates the margin to the success of that paraphrase, and predicts which task is performed.

## 2. Where the margin is measured

The margin is the similarity to the own original instruction minus the similarity to the nearest original instruction of another task. A negative margin means that another task is closer.

| Place | Representation | How it is compared |
|---|---|---|
| A. Text | TF-IDF over words, with document frequencies from the ten original instructions; character trigrams as a second version | Cosine |
| B. Language | Qwen backbone of VLA-Adapter given the instruction without an image; mean of the instruction tokens | Centred cosine |
| C. Language with image | The same tokens when the first image is also given | Centred cosine |
| D. Fused | The 64 action-query vectors passed to the action module, **concatenated**; their mean is a secondary version | Centred cosine |
| E. Action | The first chunk of eight normalized actions, flattened | Euclidean distance after centring and scaling to unit length, as in GSR |

Centred means that the mean over the ten original instructions, on the same frame, is subtracted first. C to E are computed on the first frame of each of the five initial states and averaged, so every margin is available before the rollout. The last layer is the main analysis; the other layers are supplementary.

## 3. Predictions at each place

The main value is **AUC-other**: the area under the ROC curve for failures in which another task is performed, against successes, computed within each task and then averaged over tasks. This is what the margin is supposed to explain. Failures in which only the correct object is moved are a different mechanism.

| Place | Retrieval explanation | Late-failure explanation (my reading) | My expectation for AUC-other |
|---|---|---|---|
| A. Text | No strict claim | Positive margin, weakly related to failure | 0.55–0.65 |
| B. Language | **Predicts failure; the nearest task is the one performed** | **Positive margin, weakly related to failure** | 0.60–0.70; margin positive for most failures |
| C. Language with image | Same as B | Smaller margin than at B | 0.65–0.75 |
| D. Fused | Same as B | **Negative margin, clearly higher AUC than at B** | 0.80–0.90 |
| E. Action | Same as D | Same as D | Nearest to the own task in 60–75% of cases |

**The step from B to C is a prediction of its own.** It shows what the image adds before the action queries are involved.

- Retrieval explanation: the step changes little, with a difference in AUC-other below 0.03.
- Late-failure explanation: the margin already shrinks, and some margins change from positive at B to negative at C.
- My expectation: AUC-other rises by 0.02–0.08 from B to C and by 0.08–0.20 from C to D. In 5–15% of the failures with another task, the margin is positive at B and negative at C. The reason is that the dummy image in GSR recovers less than a third of the loss, so the image contributes but is not the main part.

## 4. Decision rule

The rule uses AUC-other. Tasks with fewer than ten paraphrases in either group are left out of the average and named.

- **Retrieval explanation supported**, if all three hold: AUC-other at B is at least 0.70; the margin at B is negative in at least half of the failures with another task; and B names the performed task more often than TF-IDF does.
- **Late-failure explanation supported**, if both hold: the margin at B is positive in at least 90% of the failures with another task; and AUC-other at D exceeds that at B by at least 0.10.
- Any other result is reported as neither explanation holding fully. If B and C lead to different conclusions, I report the disagreement.

The thresholds are read on the estimates. In addition, the AUC at B must be significantly above 0.5 for the first explanation, and the difference between D and B significantly above zero for the second, under the test that belongs to the claim.

**Two claims, two kinds of test**

| Claim | Test | Meaning |
|---|---|---|
| These ten tasks | Permutation within tasks, p < 0.05. For one AUC, the outcome labels are permuted. For two places, the within-task ranks of the two margins are swapped at random for each paraphrase. | The relation holds for these ten tasks and this paraphrase set |
| New tasks | Bootstrap that resamples whole tasks, 95% interval | The relation can be expected for other tasks. If the interval includes a threshold of the rule, the claim is undecided |

B and TF-IDF are compared on the same failures with an exact McNemar test for the first claim and with the task bootstrap for the second. Many paraphrases share words, so they are not fully independent and the permutation p-values may be too small. I therefore report the effect sizes first.

## 5. Contribution under each outcome

| Outcome | Contribution |
|---|---|
| B predicts | A retrieval account for paraphrases. Chen et al. show it for instructions with a changed meaning. Failure is then predictable from the sentence alone, and the intervention selects paraphrases with the margin at B. |
| C predicts but B does not | The failure is located in the joint encoding of image and instruction, paraphrase by paraphrase. |
| Only D predicts | The cause is already published. The contribution is that failure and the performed task are predicted from the first frame without any rollout, better than with PRIDE, and that this margin can select training paraphrases. |
| No place improves on PRIDE and TF-IDF | The claim about prediction is dropped. What remains is the confusion table for a standard VLA and a negative result. |

If B does not predict, GSR is the main competitor of the intervention, because it repairs VLA-Adapter without any paraphrase data. GSR will be a baseline in the intervention protocol under every outcome. How often a failed paraphrase leads to another task is also reported under every outcome.

**Other expectations, with the same numbers as in version 1:** success over all paraphrases is 40–52%; another Goal task is performed in 20–50% of the failed paraphrases; the most frequent confusion is wine bottle on the cabinet → wine bottle on the rack; top-1 accuracy for the performed task among the nine other tasks is 45–60% for TF-IDF, 45–60% at B and 65–80% at D; the paraphrase distance of PRIDE reaches an AUC of 0.60–0.70; and D stays above B without the two wine bottle tasks.

**What I had already seen:** the results and videos of our own 50 held-out paraphrases on VLA-Adapter, the confusion table of CoBoVLA, and the numbers of GSR and Li et al.

## 6. Run and outcomes

- **Model and instructions:** the released LIBERO-Goal-Pro checkpoint; all 4,092 paraphrases of LIBERO-Para and the ten original instructions. After removing repeated sentences within a task, 3,898 distinct instructions are run, and repeated sentences share one result.
- **Order:** all instructions on official initial state 0, then state 1, up to state 4: 19,490 episodes of at most 300 steps.
- **Cost:** about 55–60 GPU hours on my own RTX 4060, one episode at a time. No cluster quota is used.
- **Saved for every instruction and state:** the representations at C and D for all 25 layers, the first action chunk, the first images, the first step at which each of the ten goal conditions holds, and how far each object moves. B does not depend on the state and is saved once for every instruction.
- **Failure of a paraphrase:** at least three of the five episodes fail. The analysis is repeated with at least one failure and with five failures.
- **Failure with another task:** another task is completed in at least half of the failed episodes of that paraphrase. The performed task is the most frequent one, with ties going to the earliest completion.
- **Other failures** are divided into correct object moved, wrong object moved and nothing moved. An object counts as moved beyond 3 cm, a drawer beyond 2 cm, and the stove knob beyond 0.1 rad.
- **Repeatability:** version 1 called the policy output deterministic. This holds for the network and the physics, but the rendered wrist image sometimes differs slightly between runs. I repeated 300 earlier episodes of the original instructions and our own paraphrases: one changed its outcome (0.3%).

## 7. Further analyses

- **Table:** PRIDE, similarity to the own instruction, text similarity and the margin at each place, with and without the two wine bottle tasks. Next to AUC-other it gives the AUC for all failures, within tasks and pooled.
- **Added value over PRIDE:** logistic regressions with PRIDE alone and with PRIDE plus the margin, fitted on nine tasks and tested on the tenth.
- **Performed task:** top-1 accuracy against chance, TF-IDF, and always naming the most frequent wrong task of the other nine tasks.
- **Classifier (supplementary):** a cosine margin measures geometry and not whether the task can be decoded. A regularized logistic regression is therefore trained at B, C and D to name the task. Its training set is independent of LIBERO-Para: at least 50 new paraphrases per task from a different generator (Qwen2.5-7B; LIBERO-Para uses Gemini 2.5 Pro), without overlap. It is then tested on LIBERO-Para. If the own task is decoded at B for a paraphrase with a negative margin, the task is still encoded there.
- **Ambiguous paraphrases:** a paraphrase is ambiguous if it can be read as asking for more than one of the ten tasks or does not identify any. Two labellers work independently: fixed word rules, and Qwen2.5-7B with a fixed prompt that does not show the correct task. **The agreement is poor.** On the 3,889 distinct paraphrases the rules flag 271, the model flags 687, and both flag 81. They agree on 79.5% of the sentences, but Cohen's kappa is only 0.08, hardly better than chance. In a random sample of 14 sentences flagged only by the model, most name the object and the place with an unusual synonym, such as "tray" for the plate, so the model partly measures its own vocabulary. Neither list was therefore taken as a reliable label on its own. The main analysis keeps all paraphrases. Further analyses remove the sentences flagged by the rules, by the model, and by either one (877). A conclusion that changes between them is reported as depending on the labelling.
- **Third labelling on a sample:** after seeing this poor agreement, I added a larger web language model, which labels a blinded random sample of 200 sentences, 50 from each combination of the two lists. The prompt, the sample and the calculation were fixed before any answer was seen. Each list is compared with the new labels by a kappa weighted back to all 3,889 sentences, with a bootstrap interval. The list with the higher value is used for the main exclusion analysis, and the other exclusions are still reported. If both values are below 0.40, the ambiguity analysis is called indicative only. **Result** (ChatGPT, free web version, without the thinking mode, 20 December 2026): the weighted kappa is 0.55 (95% interval 0.39 to 0.75) for the word rules and 0.17 (0.05 to 0.29) for Qwen2.5-7B. The word rules are therefore used for the main exclusion analysis. The agreement is moderate, not strong: all 25 sampled sentences that only the rules call ambiguous in this comparison name a "storage unit" for the wine bottle, which the new model always reads as the cabinet. The first quarter of the sample was answered twice, because the first answer was given with the thinking mode on and the other three parts without it. By a rule written before the calculation, the answer in the same mode counts. With the other answer the values are 0.53 and 0.20, and the conclusion is the same.
- No predictor is analysed, and no rule is changed, until all five states are complete.

## 8. Changes from version 1

1. The GSR column is labelled as my own reading, and Section 1 states what GSR has already shown.
2. The step from B to C is a separate prediction.
3. The contribution under each outcome is written down, and GSR becomes a baseline of the intervention.
4. The rule uses the mean within-task AUC for failures with another task. The numerical thresholds (0.70, one half, 90% and 0.10) are unchanged, but in version 1 the AUC and the 90% criterion referred to all failures.
5. The combination of vectors at D, the distance at E, and the test of B against TF-IDF are fixed.
6. A permutation test within tasks supports the claim about these ten tasks, and the bootstrap supports the claim about new tasks.
7. A classifier trained on independent paraphrases and a second, independent labelling of ambiguous paraphrases are added.
8. All layers and the first action chunk are saved, and the statement about determinism is corrected.
9. My expected AUC at D is now 0.80–0.90 instead of 0.75–0.85, and at C 0.65–0.75 instead of "close to B or slightly better", because failures with the correct object no longer count. The ranges at A and B are the same.
10. A paraphrase counts as a failure with another task only if this happens in at least half of its failed episodes. Version 1 had no such limit.
11. The word rules for ambiguous paraphrases were narrowed from 622 to 291 entries (271 distinct sentences) before the model labelled any LIBERO-Para sentence. The prompt of the model was adjusted on 68 sentences outside LIBERO-Para and then fixed. A third labelling on 200 sentences was added after the poor agreement was seen.
