# Prediction Test on VLA-Adapter: Results

22 December 2026. The rules are those of version 2 and its addendum, both sent before any result was looked at. Implementation details that these documents leave open were written down before the outcomes were read. Section 5 contains observations made after seeing the results and is marked as such.

## 1. Summary

**When a paraphrase makes the policy perform another task, this is mostly not the most similar task but one fixed task: "put the bowl on top of the cabinet".** By the rule fixed in advance, the retrieval explanation is supported in form, but several results speak against a strong conclusion. Place D is not clearly better than place E, so the prediction test is supporting material only.

## 2. Overview of the run

| Quantity | Result |
|---|---|
| Episodes | 19,490, all complete |
| Success, each distinct sentence counted once | 46.0% |
| Success, weighted to all 4,092 paraphrases | 46.7% (published: 46.3%) |
| Original instructions | 48 of 50 episodes succeed |
| Failed paraphrases (at least three of five episodes) | 2,083 of 3,888 |
| Of these, another task performed | 739 (35.5%) |
| Eligible tasks | 8 of 10; at least 5 are required, so the rule applies |

"Open the middle drawer" and "put the bowl on top of the cabinet" have almost no failures with another task and are not eligible.

## 3. Results at each place

Eight eligible tasks, 737 failures with another task:

| Place | AUC-other | 95% interval (tasks resampled) | Negative margin among these failures | Performed task named correctly |
|---|---|---|---|---|
| A. Text (TF-IDF) | 0.88 | 0.84–0.92 | 37% | 26% |
| B. Language | 0.84 | 0.76–0.92 | **57%** | 35% |
| C. Language with image | 0.87 | 0.80–0.93 | 43% | 17% |
| D. Fused | **0.97** | 0.94–0.99 | 46% | 33% |
| E. First action chunk | 0.94 | 0.87–0.99 | 54% | 34% |
| PRIDE paraphrase distance | 0.91 | 0.87–0.95 | – | – |
| Always the most frequent wrong task | – | – | – | **75%** |

- D exceeds B by 0.128 (p = 0.0001; interval over tasks 0.07 to 0.19).
- C exceeds B by 0.024, and D exceeds C by 0.104. In 9.0% of the failures the margin is positive at B and negative at C.
- The margin at B is also negative for 28% of the successful paraphrases, so a negative margin does not imply failure.

## 4. Decision rule

**Retrieval explanation: all criteria are met.** AUC-other at B is 0.84 (0.70 required) and significantly above 0.5; 57% of the margins are negative (one half required); and B names the performed task more often than TF-IDF, 35% against 26% (exact McNemar p = 0.0001).

**Late-failure explanation: not supported.** The margin at B is positive in only 43% of the failures; 90% is required.

**Four qualifications belong to this result:**

- **B and C disagree.** At C, only 43% of the margins are negative, and the performed task is named less often than by TF-IDF.
- **B is not better than simple measures.** Its AUC is below that of PRIDE (by 0.065) and of TF-IDF (by 0.04), both significant for these ten tasks.
- **For new tasks the claim is undecided.** The interval for the 57% is 39% to 73%, and the interval for B minus TF-IDF in naming the task is −12 to +26 percentage points.
- **One criterion depends on the ambiguity list.** Without the sentences flagged by the word rules, which is the main exclusion analysis, the share is 55% and the conclusion is unchanged. Without the sentences flagged by either list it is 49%.

**D against E: D is not clearly better.** For failure the difference is 0.033 (0.05 required). For the performed task D is one percentage point lower (p = 0.67). By the addendum, no contribution is claimed for D.

The remaining repeated analyses (without the wine bottle tasks, without the "storage unit" sentences, and with failure defined as at least one or all five episodes) lead to the same conclusions. Without the wine bottle tasks, E names the performed task more often than D.

## 5. Observation made after seeing the results

**Most failures with another task end in the same task.** Of 739 paraphrases, 554 (75%) end with the bowl on top of the cabinet:

| Instructed task | Paraphrases that performed another task | Of these, bowl on top of the cabinet |
|---|---|---|
| Cream cheese in the bowl | 138 | 137 |
| Bowl on the plate | 122 | 120 |
| Bowl on the stove | 105 | 99 |
| Wine bottle on top of the cabinet | 136 | 80 (51 wine bottle on the rack) |
| Push the plate to the front of the stove | 77 | 45 |
| Open the top drawer and put the bowl inside | 75 | 32 (41 opened the middle drawer) |
| Turn on the stove | 54 | 22 |
| Wine bottle on the rack | 30 | 19 |
| Bowl on top of the cabinet | 2 | – |

**This is not an artefact of the success check.** In these episodes the bowl moves by at least 30 cm, and the task is completed at about the usual time. Among the 8,989 successful episodes the same condition was triggered by mistake or in passing only once. I also recorded four episodes and saw the bowl placed on the cabinet.

**Closeness to a competing task adds almost nothing.** The similarity to the own instruction alone predicts failure as well as the margin: 0.85 against 0.84 at B, 0.97 against 0.97 at D, and 0.97 against 0.94 at E.

**Interpretation:** when the instruction is not recognised, the policy seems to fall back on a default task rather than being drawn to the nearest one.

## 6. Test without a valid instruction

This test was planned after the observation above. The rule and the prediction were written before it was run. VLA-Adapter received an empty string, "do something" and "xxx" in the scenes of all ten tasks, on states 0 to 4:

| Instruction | Episodes | Any task completed | Of these, bowl on top of the cabinet |
|---|---|---|---|
| Empty | 50 | 29 (58%) | 21 (72%) |
| "do something" | 50 | 13 (26%) | 4 (31%) |
| "xxx" | 50 | 12 (24%) | 6 (50%) |
| All | 150 | 54 (36%) | **31 (57%)**, interval over scenes 44% to 69% |

- **By the rule, the same default task is supported:** it is the most frequent completed task for all three instructions and accounts for at least half of all completions.
- The evidence is clear only for the empty instruction. The other two led to too few completions to be judged alone, and the lower end of the interval is below one half.
- I had already seen ten of these episodes (empty instruction, state 0). Without them the share is 56%.
- I expected a task to be completed in 60–85% of the episodes. The result, 36%, is much lower.

**The default task explains only part of the failures.** It accounts for 27% of all failed paraphrases. For 65%, no other task was performed in at least half of the failed episodes.

## 7. Relation to published work

- **The default task itself is known.** Xie and Alanwar (arXiv 2609.07474) report that OpenVLA-OFT and pi0.5 execute one default task on LIBERO-Goal when given gibberish or an empty string. Jang et al. (arXiv 2610.41609) find the same for five of six models: without a valid instruction, their completions concentrate on one or two tasks.
- **Not found in my search:** a count of whether paraphrases with the correct meaning fail into this default task; a direct comparison of this explanation with the nearest-task explanation; and results for VLA-Adapter.
- A contribution would therefore be the link between failed paraphrases and the known default task, not the discovery of the default task. The search was limited and may have missed work.

## 8. My predictions against the results

| Prediction | Expected | Observed | As expected |
|---|---|---|---|
| Overall success | 40–52% | 46.0% | Yes |
| Another task among failed paraphrases | 20–50% | 35.5% | Yes |
| Most frequent confusion | Wine bottle, cabinet to rack | Cream cheese in bowl to bowl on cabinet | No |
| AUC-other at A | 0.55–0.65 | 0.88 | Too low |
| AUC-other at B | 0.60–0.70 | 0.84 | Too low |
| AUC-other at C | 0.65–0.75 | 0.87 | Too low |
| AUC-other at D | 0.80–0.90 | 0.97 | Too low |
| AUC-other at E | 0.75–0.88 | 0.94 | Too low |
| AUC of PRIDE | 0.60–0.70 | 0.91 | Too low |
| Margin at B positive for most failures | Yes | 43% positive | No |
| Rise from B to C, from C to D | 0.02–0.08, 0.08–0.20 | 0.024, 0.104 | Yes |
| Positive at B and negative at C | 5–15% | 9.0% | Yes |
| D minus E in AUC-other | −0.03 to +0.06 | 0.033 | Yes |
| Task named by TF-IDF, B, D | 45–60%, 45–60%, 65–80% | 26%, 35%, 33% | Too high |
| D above B without the wine bottle tasks | Yes | Higher by 0.10 | Yes |

## 9. Limitations

- One released model and one suite, with ten tasks in one scene.
- Many paraphrases share words, so the p-values may be too small.
- The default-task explanation was formed after seeing the results. It needs a test with written predictions on another model or scene.
- The classifier of version 2 (supplementary) has not been run yet.

## 10. Consequence for the intervention

The intervention assumes that paraphrases close to a competing task are the most useful for training. In VLA-Adapter, closeness to a competing task adds almost nothing, so the expected advantage of Near over Random is smaller than I assumed. Our own policy has not been checked. I therefore suggest holding the 30 training runs until this has been discussed.
