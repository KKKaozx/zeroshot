# Intervention Protocol: Training Paraphrases Chosen by Their Closeness to a Competing Task

21 December 2026. No model has been trained for this protocol. When it was written, no success or failure on LIBERO-Para had been looked at, and no margin had been computed on LIBERO-Para.

## 1. Question

It is already known that adding paraphrases during training reduces failures caused by paraphrasing (Li et al., arXiv 2610.19438). Kurihara and Sunamoto (arXiv 2611.24076) trained on the synonyms that their model handled worst, which also helped, but they did not compare this with a random choice.

The question here is: **with the same number of paraphrases, is it better to choose those that lie closest to another task than to choose at random?** And if so, is the reason the closeness to another task, or only that the sentences are harder?

## 2. Four conditions

Our own policy on LIBERO-Goal. Each task has its original instruction plus 5 paraphrases; during training one of the six is drawn with equal probability.

| Condition | How the 5 paraphrases are chosen | New training needed |
|---|---|---|
| None | No paraphrases | No, the ten seeds already exist |
| Random | Drawn at random from the candidates | 10 runs |
| Far | Far from the own original instruction, **and also far from the other tasks** | 10 runs |
| Near | **Equally far** from the own original instruction, but **close to another task** | 10 runs |

- Ten paired seeds (42–51), 30 new training runs. For a given seed, all conditions use exactly the same batches and random numbers; only the sentences differ.
- Data, model and number of updates (60,000) are the same as before.

## 3. Why Far and Near are matched

Your original wording was "farthest from the own instruction" and "nearest to the competing task". I first tried this on 3,324 sentences generated for the purpose (text only, without LIBERO-Para), and choosing literally in this way causes a problem:

| Choice | Similarity to the own original instruction | Similarity to the nearest other task |
|---|---|---|
| Random | 0.41 | 0.27 |
| Farthest from the own instruction | 0.17 | 0.17 |
| Nearest to a competing task | **0.51** | 0.53 |

The sentences nearest to a competing task are even closer to their own original instruction than random sentences are. They change hardly any words, so they are close to everything. The two groups would then differ in two respects, and a difference in results could not be attributed to either.

**The fix:** both groups are equally far from the own original instruction (within 0.02 for each task), and only their closeness to another task differs. The trial shows that this is possible:

| Choice | Similarity to the own original instruction | Similarity to the nearest other task |
|---|---|---|
| Far (matched) | 0.26 | 0.13 |
| Near (matched) | 0.27 | **0.29** |

In four tasks the two groups separate only weakly (tasks 5, 2, 6 and 9, with differences of 0.12, 0.11, 0.11 and 0.04, against about 0.21 for the other tasks). Once the final candidates are fixed, these numbers will be reported for every task.

## 4. Candidate sentences

- The local Qwen2.5-7B proposes synonyms for each object, place and verb, and these are combined in fixed sentence patterns. **LIBERO-Para is not consulted**, and I do not pick the words myself.
- Words that could mean two things in this scene are removed; for example, "dish" could mean the bowl or the plate.
- Sentences identical to a LIBERO-Para sentence are removed from the test set, and their number is reported.
- Only **direct commands** are used. The following types never enter training and are kept for testing: questions, hints, "I need …", "could you …?", "first … then …", and long sentences with a purpose clause.
- Every chosen sentence (at most 150) is read once to confirm that it fits only one task. A sentence that does not is replaced by the next one of the same group, and the replacement is recorded.

## 5. Where similarity is measured for the choice

By default at B, the frozen CLIP text encoder. It does not change with training, so the ten seeds can share the same sentences.

**Rule, fixed now:** the prediction test on our own policy (Section 3 of the addendum) is run first. If AUC-other at the adapter output D exceeds that at B by at least 0.10, the choice is made at D (averaged over the ten models without augmentation); otherwise at B. Training starts only after this is decided.

## 6. Evaluation

- **Paraphrases:** 30 LIBERO-Para paraphrases per task drawn at random, 15 of types seen in training (word changes only) and 15 of unseen types. Each is run on the same states 0–2. The draw uses a fixed seed and is not changed afterwards.
- **Original instructions:** states 0–24.
- 1,150 episodes per model, 46,000 for the 40 models. At every step the goal conditions of all ten tasks are recorded.

**Three outcomes:**

1. Success on paraphrases (primary);
2. The share of failures in which another task is performed;
3. The change of the margin at the adapter output. The margin at B cannot change, because the encoder is frozen.

Success on the original instructions is also reported, to confirm that it does not drop.

## 7. Statistics

One number per seed; two-sided Wilcoxon signed-rank test, n = 10.

- **Two primary comparisons:** Near against Random, and Near against Far, on outcome 1, with Holm correction over the two at level 0.05.
- All other comparisons (outcomes 2 and 3, seen and unseen types separately, comparisons with None) are secondary and reported with effect sizes and uncorrected p-values only.
- **Detectable difference:** by simulation, ten seeds give about 80% power when the true difference is about 1.2 standard deviations, with the Holm correction included. On the first three seeds, paraphrase augmentation minus no augmentation was 10.8, 16.8 and 10.4 points, a standard deviation of about 3.6 points. On this estimate, **a difference smaller than about 4 points will probably not be detected**. A standard deviation from three seeds is a rough estimate.
- A non-significant result is reported as "no evidence of a difference", and no seeds are added.

**Interpretation:**

| Result | Conclusion |
|---|---|
| Near better than both Random and Far | Closeness to a competing task is what helps |
| Near and Far similar, both better than Random | What helps is difficulty, not the competing task |
| Near and Random similar | Choosing is not worth it; adding any paraphrases is enough |
| Near worse than Random | Choosing confusable sentences is harmful; reported as found |

## 8. Baselines

**(a) Replacing the paraphrase at test time by the nearest training instruction.** No training: the original instruction most similar to the paraphrase is found and given to the model without augmentation. Two ways of finding it: CLIP at B, and character trigrams.

- This baseline **will probably be the best**. Li et al. report that it finds the right task in 95.5% of cases, so success will be close to that on original instructions.
- It only works when the tasks are this fixed set of ten and cannot handle a new task. It is therefore an upper reference, not a method of the same kind, and the thesis will say so.

**(b) GSR.**

- Its code and VLA-Adapter weights are public (MIT licence), so no training is needed. It is compared with the original VLA-Adapter on the same LIBERO-Para sentences and initial states, starting with state 0 (about 3,900 episodes, about 9 hours on my own computer, estimated).
- Our own policy already uses a frozen text encoder that does not see the image, which is the main idea of GSR, so no separate GSR version of our policy is built.

## 9. Confirmation on VLA-Adapter if it works

Our own policy succeeds in only 30–40% of Goal episodes, which alone is not convincing. **If Near is significantly better than Random**, a short fine-tuning of the released VLA-Adapter follows (if not, I will discuss it with you first):

- Four conditions: fine-tuning on original instructions only (control), Random, Far and Near; 3 seeds each, 12 runs.
- The place used for the choice follows the prediction test on VLA-Adapter: B if B predicts, otherwise D.
- Compared with GSR on the same sentences.
- The number of updates and the time are only known after a trial run. A separate protocol will be written then and sent to you before running.

## 10. My expectations

| | Expectation |
|---|---|
| Random minus None (success on paraphrases) | +8 to +15 points |
| Near minus Random | 0 to +5 |
| Near minus Far | 0 to +4 |
| Share with another task performed, Near minus Random | −1 to −6 |
| Margin at the adapter output | increases most for Near |
| Nearest training instruction | within 3 points of success on original instructions |

In other words, I expect the direction to be right, but **the two primary comparisons will probably not reach significance**.

**What I have already seen:** on the first three seeds, light paraphrase augmentation raised success on Goal paraphrases from 25% to 38%. The first row is therefore not a true prediction.

## 11. Cost

All estimated from earlier speeds, not measured.

| Step | A40 hours |
|---|---|
| Prediction test on our own policy (from the addendum, done first) | about 75 |
| 30 training runs | about 67 |
| Evaluation, 46,000 episodes | about 90 |
| Nearest-training-instruction baseline (only re-running wrongly matched cases) | about 5 |

The cluster runs at most two jobs at a time. With queueing, this takes about **7–9 days** after the ten-seed evaluation ends. The candidate sentences and the programs can be prepared now.
