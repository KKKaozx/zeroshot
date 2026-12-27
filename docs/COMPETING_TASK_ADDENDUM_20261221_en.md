# Prediction Test on VLA-Adapter: Addendum to Version 2

21 December 2026. When this addendum was written, the rollouts were still running: about 38% of the episodes were complete when I started it, and about 57% when the human labelling in Section 8 was finished. No margin, classifier or other predictor has been computed, and no success or failure of the formal run has been looked at; only the number of completed episodes was checked. Nothing below changes the rollouts. Version 2 itself stays unchanged; where the two differ, this addendum applies.

## 1. At least five eligible tasks

- A task is eligible if it has at least ten paraphrases that fail with another task performed and at least ten paraphrases that succeed.
- **The decision rule is applied only if at least five tasks are eligible.** With fewer, no rule is applied and the results are described task by task.
- All three quantities of the rule (AUC-other, the share of negative margins, and the top-1 accuracy for the performed task) are computed on the eligible tasks only. The permutation test and the bootstrap also use only these tasks. I report how many tasks are eligible and which ones.
- The share of negative margins pools the failures of the eligible tasks, so one or two tasks can dominate it. I therefore also report it computed within each task and then averaged over tasks.

## 2. Place E as a baseline

D is passed directly to the action module, and E is the first action chunk produced from it. Both need a single forward pass. D is therefore useful only if it predicts better than E.

| What is predicted | D counts as clearly better than E if |
|---|---|
| Whether a paraphrase fails (AUC-other) | higher by at least 0.05, and p < 0.05 in the within-task permutation test |
| Which task is performed (top-1 accuracy) | higher by at least 5 percentage points, and p < 0.05 in an exact McNemar test |

The two are judged separately. Where D is not clearly better than E, no contribution is claimed for D on that outcome. If D is better on neither, the prediction test is supporting material only, and the contribution must come from the intervention and the second setting.

This replaces the row "Only D predicts" in Section 5 of version 2.

**My expectation:** AUC-other at E is 0.75–0.88, and D minus E lies between −0.03 and +0.06, so D will most likely **not** be clearly better than E for whether a paraphrase fails. For the performed task, D may be higher by 0 to 15 percentage points, because two tasks that move the same object start with almost the same actions.

## 3. Our own policy (LIBERO-Goal, seeds 42–51)

Places: A, text; B, output of the frozen CLIP text encoder (mean over the valid tokens); D, output of the adapter; E, first action chunk (with fixed noise). There is no C, because image and language first meet inside the adapter.

**(a) Does paraphrase augmentation enlarge the margin at the adapter output? No rollouts needed.**

- 20 models (ten seeds × no augmentation / paraphrase augmentation), with all LIBERO-Para paraphrases and the first frames of states 0–4.
- One number per model: the margin is averaged within each task, then over the ten tasks. The ten seeds are paired; two-sided Wilcoxon signed-rank test, p < 0.05.
- Six of our 50 training paraphrases are identical to LIBERO-Para sentences. These six are removed first.
- The margin at B is identical in both conditions, because the text encoder is frozen.
- My expectation: the margin is larger with augmentation, in the same direction for at least eight of the ten seeds.

**(b) Does the margin predict success or failure? Rollouts needed.**

- The ten models without augmentation. For each model and task, the lowest-numbered initial state on which the original instruction succeeds is chosen, and every paraphrase is run once on that state. A failure can then be attributed to the paraphrase. Tasks on which the original instruction never succeeds are skipped and named.
- AUC-other is computed for each seed and averaged over the ten seeds, with the same decision rule. A task must be eligible in at least five seeds.
- About 39,000 episodes. From earlier speeds this is about 75 A40 hours, **not measured**. It runs after the evaluation of the ten seeds.
- My expectation: AUC-other at B is 0.55–0.70.
- These results are reported separately from VLA-Adapter and not pooled with them.

## 4. A further released model: pi0.5

**Feasible on the cluster, after the ten-seed jobs are finished.**

- The released LIBERO weights are about 7.5 GB, and the official documentation states more than 8 GB of GPU memory for inference. My own GPU (8 GB) is too small; an A40 (48 GB) is sufficient.
- 3,898 episodes per initial state, estimated at 15–25 GPU hours, **not measured**. I will first time 100 episodes, then complete state 0, and then decide whether to add states.
- Its published success on LIBERO-Para is 73.6% (GSR, Table 2), so about 1,000 paraphrases are expected to fail. However, in GSR 94.1% of its predicted actions remain nearest to the own task, so failures with another task may be rare and **fewer than five tasks may be eligible**. In that case the results are described task by task, as in Section 1.
- The places must change. From the released code, instruction and image attend to each other in PaliGemma from the first layer onwards, and the action expert reads them directly at every layer, so there is no separate place D. I therefore compare only A, B, C (all 18 layers) and E. The question becomes: from which layer onwards does a paraphrase lie closer to another task?
- SmolVLA also has no single control point, but its success on LIBERO-Para is only 4.5%, too few successes for a comparison.

## 5. Classifier

- **It can only be read in one direction.** If the task is recognised from LIBERO-Para sentences, the task is encoded. If it is not recognised, nothing follows, because the two sets of paraphrases differ by construction.
- **It is trained on official initial states 5–9**, which do not overlap with states 0–4 used for evaluation.
- Every training sentence is paired with the first frames of **all ten tasks**, not only with its own task's scene. The initial scenes of different tasks differ slightly, and otherwise the classifier could recognise the task from the image rather than from the sentence.

## 6. Counts and weights

- **Why 3,898 and not 3,899:** one LIBERO-Para "paraphrase" is identical to the original instruction (task 5, "put the bowl on top of the cabinet", id obj_lexical_addition_deletion_eval5_ver9). Hence 3,889 + 10 − 1 = 3,898.
- **For the comparison with the published 46.3%**, results are weighted by repetition, that is, all 4,092 paraphrases are used.
- **In the prediction analysis** each distinct sentence counts once, because repeated sentences are not independent data. The sentence identical to the original instruction is excluded from the prediction analysis, which leaves 3,888 distinct paraphrases.

## 7. Disk space

Representations are saved in half precision from the start. An episode takes 3.35 MB on average, about 65 GB in total, with 148 GB free on the disk. A check of 400 files found all values finite and no overflow.

## 8. Ambiguous paraphrases

- No further language model is added. **One person** labels the same 200 sentences without seeing any earlier labels and without using AI. **This person's labels are the reference.** The ChatGPT labels are kept for the record only and decide nothing.
- **The person is myself, the author**, because no suitable third person was available. Three limitations, stated openly:
  - while labelling, I saw neither the earlier labels nor the correct task;
  - I had pasted the ChatGPT answers into the record at the time, but did not read them one by one;
  - I know the hypotheses of the study, and the "storage unit" question was raised in your email. I did not consider it deliberately while labelling, but partway through I asked how a sentence containing "storage unit" would be scored, so the labelling of these sentences cannot count as strictly blind. If you consider it necessary, another person can label the sample again.
- The labelling must be finished before any predictor is computed.
- Of the word rules and Qwen, the list that agrees better with this person is used for the main exclusion analysis. If both kappas are below 0.40, the analysis is indicative only.
- **Confusions of the wine bottle are always reported twice: with and without the "storage unit" sentences.** There are 74 such distinct sentences: 17 for the rack task and 57 for the cabinet task.
- Whether these 74 count as ambiguous is also decided by this person. The 200-sentence sample contains 28 of them (10 rack, 18 cabinet). For each of the two tasks separately: if the person finds both the rack and the cabinet plausible in at least half of the sampled sentences, all such sentences of that task count as ambiguous.
- If they do, placing the wine bottle on the rack is not treated as a misunderstanding.

**Result** (labelling finished on 21 December 2026, before any predictor was computed; the answers have not been changed since):

| Automatic list | Weighted kappa with the person | 95% interval |
|---|---|---|
| Word rules | 0.491 | 0.341 to 0.711 |
| Qwen2.5-7B | 0.045 | −0.065 to 0.173 |
| ChatGPT (record only) | 0.422 | 0.247 to 0.633 |

- **The word rules are used for the main exclusion analysis**: they agree better, and their estimate is above 0.40. The lower end of the interval is below 0.40, and I state this.
- Of the sampled sentences that the word rules flag as ambiguous, the person also finds 96 of 100 ambiguous. Of those the rules do not flag, the person still finds 12 of 100 ambiguous. The list is therefore **precise but incomplete**. Weighted to all paraphrases, about 18% are ambiguous, while the word rules flag 7% (271 of 3,889).
- **"Storage unit": the person found both the rack and the cabinet plausible in 10 of 10 rack sentences and 18 of 18 cabinet sentences.** By the rule above, all 74 count as ambiguous. They were already all on the word-rule list, so the list does not change.
- After removing the ambiguous sentences, 221–402 distinct paraphrases remain per task.

## 9. Order

The intervention protocol now has priority and follows as a separate document. The protocol for the LIBERO-90 scenes comes after it.
