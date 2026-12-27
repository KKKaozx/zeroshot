# Phrase Test: Changes Made Before the Run

25 December 2026. When this note was written, **no formal episode of the phrase test had been run**. The main test, the criteria and the predictions of the original protocol are unchanged. This note describes only what was added.

## 1. Part C: a second version with the clause first

- The original 260 sentences stay as they are, for example "now put the bowl on the plate while I turn on the radio".
- 260 sentences were added. They contain the same words, but the clause comes before the command and is followed by a comma: "While I turn on the radio, now put the bowl on the plate".
- The total number of sentences rises from 445 to 705.

| Model | Sentences | Episodes per model |
|---|---|---|
| Our policy, 20 models | 635 (without part D) | 2,535 (before: 1,755), 50,700 in total |
| VLA-Adapter | 705 | 3,525 (before: 2,225) |

**Secondary results** (they do not change the main conclusion):

1. The effect of each of the three phrases when the clause comes first, with the same criteria as the main test and a Holm correction over the three phrases.
2. The effect of position: the phrase effect with the clause first minus the phrase effect with the clause last.
3. The change from the plain sentence to the phrase sentence and to the control sentence, for the predicted task and for the success rate of the own task. This shows the effect of the whole clause and not only of the phrase.

## 2. Nearest-task table in VLA-Adapter's own language representation

The representation is the same as the instruction-only one in the earlier LIBERO-Para analysis: no image, last layer, mean over the words of the instruction, minus the mean of the ten original instructions. Only sentences were read, and the policy was not run.

| Sentences | Nearest is the own task | Nearest is the predicted task |
|---|---|---|
| A: on top of | 1/15 | **14/15** |
| A: control, onto | 13/15 | 2/15 |
| C, clause last: turn on / control | 84% / 82% | 13% / 16% |
| C, clause last: open the / control | 90% / 92% | 2% / 0% |
| C, clause last: push ... to the front of / control | 80% / 60% | 4% / 0% |
| C, clause first: turn on / control | 0% / 0% | **100% / 100%** |
| C, clause first: open the / control | 30% / 42% | 18% / 2% |
| C, clause first: push ... to the front of / control | 18% / 31% | **69%** / 0% |

- **The argument also holds for VLA-Adapter.** In part A, the phrase and the nearest task change together and cannot be separated. In part C with the clause last, the phrase and control sentences mostly have the same nearest task, so the two explanations can be separated.
- **The exception is "push ... to the front of".** The nearest task differs in 14 of 45 pairs with the clause last, and in 32 of 45 with the clause first. With the clause first, this phrase cannot separate the two explanations, and the results will say so.
- **"Turn on" with the clause first is especially useful.** In all 45 pairs, both the phrase and the control sentence are nearest to "turn on the stove". If the position of the whole sentence matters, both should turn on the stove more often. If the phrase matters, only the phrase sentence should.
- The result depends on the layer. In layer 12, in the middle of the network, "push" already cannot separate the explanations with the clause last (69% of the phrase sentences are nearest to the predicted task, against 47% of the controls). The main table uses the last layer, as before.

## 3. Part D: two explanations

- **Explanation 1 (place noun):** the policy performs the default task, the bowl on the cabinet, when the place noun is unfamiliar.
- **Explanation 2 (the word "bowl"):** the policy performs the default task when the sentence contains "bowl" and the rest is not recognised.

The predictions for each pair were saved before the run. In summary:

| Tasks | Pairs | Explanation 1: more default tasks with | Explanation 2: more default tasks with | Agreement |
|---|---|---|---|---|
| Bowl on the plate, bowl on the stove | 10 | the new place noun | the new place noun | agree |
| Cream cheese in the bowl | 5 | the new place noun | **the new object noun** | opposite |
| Push the plate, wine bottle on the rack, wine bottle on the cabinet | 15 | the new place noun | **neither sentence** | differ |

**Criteria:**

- Explanation 1 is supported if the difference over all 30 pairs is at least 10 percentage points with p < 0.05, **and** the same holds for the 20 pairs in which the explanations disagree. If only the first condition is met, the effect cannot be assigned to the place noun.
- Explanation 2 is supported if, in the 15 pairs in which only one sentence contains "bowl", this sentence leads to the default task more often by at least 10 points with p < 0.05, **and** the default task stays below 10% in the 15 pairs without "bowl". If only the first condition is met, I will write that the word has an influence, but that the default task also occurs without it.
- The cream cheese task has only five pairs, so its p-value cannot fall below 0.0625. It is reported only as a description.

## 4. Distance to the original instruction

- The distance is 1 minus the similarity to the own original instruction, in the same representation as above.
- **The sentence with the new object noun is further away in all 30 pairs**, by 0.35 on average.
- If the new place noun nevertheless leads to more default tasks, a larger distance cannot explain it. In the cream cheese task, however, the sentence with the new object noun both keeps "bowl" and is further away, so explanation 2 and distance cannot be separated there.
- The distance is used as a covariate: the difference in the rate of the default task is regressed on the difference in distance. I report the estimated difference at equal distance and test it by randomly flipping the signs of the residuals.
- No pair has a positive difference in distance. Equal distance therefore lies at the edge of the data, and the estimate will be imprecise. The 10 pairs whose distances differ by no more than 0.25 are also listed separately.

## 5. What the saved data already show

I looked at the following saved VLA-Adapter results on LIBERO-Para **before** writing the predictions for Section 3, so these predictions are not blind. The table gives the share of all sentences that led to the default task. "Only" refers to the nouns: the action expression may also differ. The task of pushing the plate has no sentences in which only one noun is replaced. With both nouns replaced, its rate is 15% (45/308).

| Task | Only the place noun replaced | Only the object noun replaced | Both replaced (no "bowl" in the sentence) |
|---|---|---|---|
| Bowl on the plate | 81% (29/36) | 0% (0/23) | **67%** (88/132) |
| Bowl on the stove | 22% (2/9) | 0% (0/28) | **57%** (89/157) |
| Cream cheese in the bowl | 0% (0/20) | 23% (16/69) | **67%** (118/176) |
| Wine bottle on the rack | 6% (4/69) | 0% (0/71) | 13% (15/114) |
| Wine bottle on the cabinet | 6% (2/33) | 24% (19/79) | 34% (58/172) |

- When only one noun is replaced, the first three tasks agree with explanation 2.
- When both nouns are replaced, the sentence no longer contains "bowl", but the default task is still frequent. **The word "bowl" is therefore not necessary**, and explanation 2 in its literal form cannot account for all results.
- Explanation 1 is not sufficient either, because the cream cheese task and the wine bottle on the cabinet go in the opposite direction.
- **The wine bottle on the cabinet has a further problem.** After "wine bottle" is replaced, the sentence still contains "on top of the cabinet" and differs from the instruction of the default task only in the object. The policy may then simply perform the most similar task. The results without this task are therefore also reported.

## 6. Additional predictions, written before the run

| Statement | Prediction | Confidence |
|---|---|---|
| Our policy: no effect of any of the three phrases with the clause first | yes | 70% |
| Our policy: lower success on the own task with the clause first than with the clause last | yes | 75% |
| VLA-Adapter: no effect of any of the three phrases with the clause first | yes | 70% |
| VLA-Adapter: lower success on the own task with the clause first than with the clause last | yes | 85% |
| VLA-Adapter: the **control** sentences of "turn on", clause first, turn on the stove at most 10 points more often than the plain sentences | yes | 60% |
| D: explanation 1 is **not** supported in the 20 pairs in which the explanations disagree | yes | 90% |
| D: the word "bowl" has an influence (15 pairs) | yes | 75% |
| D: the cream cheese task is reversed again | yes | 80% |
| D: the default task reaches at least 10% in the pairs without "bowl" | yes | 50% |

The original prediction that part D is supported (65%) is kept and will be scored. After seeing the data in Section 5, my confidence has fallen to about 50%.

## 7. Analysis program

The second version of the analysis program was fixed before the run and tested with artificial data. It refuses to run on incomplete data. The checksums of the sentences, the predictions and the program were saved before the run.
