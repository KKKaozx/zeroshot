# Training Study: Additions to the Protocol

27 December 2026. **No training has started; the first job is waiting in the cluster queue.** The protocol of 25 December is unchanged, except for the correction in Section 2. This note adds the three points you asked for.

## 1. Differences from the closest papers

None of the papers I read does either of the two training studies.

| Paper | What it does | How our study differs |
|---|---|---|
| Kulcsar et al., 2612.18169 and hal-05888083 | Grasping one object. Once the colour word no longer predicts the action, the colour-word shortcut largely disappears. This is done by duplicating demonstrations and changing images and instructions | The demonstrations, images and actions stay the same, and **only the sentences change**; ten tasks; we look at which task is completed |
| Kurihara and Sunamoto, 2611.24076 | Synonyms for the landmark words are added in training, and success with unseen synonyms rises from 61–65% to 98–100%. Another experiment varies how often a destination phrase and an action occur together | The aim is not a higher success rate. All instructions are correct, and we change only whether a phrase is **exclusive or shared** |
| Shortcut Learning, 2508.06426 | The structure of the data (viewpoints and object positions) is changed to create shortcuts | We take over the idea but change the language |
| LIBERO-CF, 2602.17659 | Default behaviour is attributed to well-learned tasks and frequent objects, but the frequency of demonstrations is not changed in training | The bowl condition changes the frequency directly |

**The thesis will not claim** to be the first training experiment showing that words in an instruction can become shortcuts.
**It can ask** whether, with several tasks in one scene, changing only the sentences reduces a shortcut, and whether the policy then performs a different task.

## 2. Why a difference must come from training, and the limits of this argument

**What holds:**

1. The text encoder is frozen and is the same in all four conditions. A test sentence therefore has exactly the same text features in all of them, and the same distances to the ten original instructions.
2. The training sentences of the owner task of a phrase are identical in the exclusive and shared sets. The distance between a test sentence and the owner task is therefore also the same.
3. The demonstrations, the network, the number of updates and the seeds are the same. Only the sentences of the other tasks differ.
4. A difference between exclusive and shared use can therefore only come from the different training sentences.

**What was stated too strongly.** The protocol of 25 December said that the nearest task is the same in all four sets. I checked this again with all 120 test sentences. The answer depends on how "nearest" is defined:

| Definition | Sentences whose nearest task differs between exclusive and shared use |
|---|---|
| Nearest **single training sentence** (used in the protocol) | 1–2, all from the bowl-on-the-plate sentences that are only described; **none in the main test** |
| **Average** of the training sentences of each task | 2–4, of which 2–3 are among the 6 main-test sentences with "put the bowl on top of the stove"; they move from the cabinet or the stove to the **plate** |

The reason is simple. In the shared set, the sentences of the plate task also contain "on top of" and are therefore closer to the test sentences.

**Consequences:**

- The thesis can say that the difference comes from the change in the training sentences. This is a causal statement.
- It cannot say that the difference is unrelated to text similarity.
- **A descriptive result is added to separate the two.** If the test sentences only become more similar to the plate task, the bowl should go **to the plate** more often with shared use. If the policy has learned that "on top of" does not belong only to the cabinet, the bowl should go **to the stove** more often. I will report where the episodes go that no longer end at the cabinet. My prediction is mainly to the stove (confidence 60%).

The main test and its criteria are unchanged.

## 3. Bowl condition, second stage: one other task drawn more often

### When it is run

**Only if the main test of the first stage is supported.** If it is not supported or is undecided, the second stage is not run. This rule and the predictions below are written now, before any result.

### Which task

You gave "put the wine bottle on the rack" as an example. After looking at our ten models without augmentation, I suggest **"turn on the stove"** instead:

| Task | Success with the original instruction (mean of ten models) | Models with at least 10% success | Completions under an empty instruction (of 540) |
|---|---|---|---|
| Wine bottle on the rack (your example) | 8% | 3 | 127, of which 119 come from one seed |
| Wine bottle on the cabinet | 44% | 9 | 149, of which 141 come from one seed |
| Cream cheese in the bowl | 13% | 5 | 0 |
| Push the plate | 28% | 8 | 0 |
| Open the middle drawer | 34% | 6 | 17 |
| **Turn on the stove** | **79%** | **9** | **2** |

- **The problem with the wine bottle on the rack:** most models cannot do it. Even if the default tendency moved towards it, this would not be visible.
- **Advantages of the stove:** the policy can already do it, so an increase cannot be explained only by better skill. It almost never occurs under an empty instruction, so a change is easy to see. Its hand path is also the easiest to recognise: over the first 48 steps it is 21 cm away from the closest other task, against 7–10 cm for the other tasks that do not move the bowl.
- **Disadvantage:** no object is moved, so it is a different kind of action from the bowl tasks.

### Training and evaluation

- In the new condition, "turn on the stove" is drawn four times as often. Its share of the training samples rises from 7% to 23%, and that of the bowl tasks falls from 39% to 32%.
- Everything else is as in the first stage: ten seeds (42–51), the same number of updates, the same reference models, and 600 episodes per model.
- This needs 10 more training runs (about 22 A40 hours) and about 9 A40 hours for evaluation.

### Test

- **Main result:** the share of "turn on the stove" among the tasks completed under an empty instruction. The new condition and the reference are paired by seed in a two-sided Wilcoxon test.
- **Supported if** the share rises by at least 10 percentage points and p < 0.05.
- Pairs with fewer than 5 completions are left out. If fewer than 8 pairs remain, the result is "undecided".
- **Second result:** the share of episodes in which the hand moves towards the stove in the first 48 steps.

**Sensitivity.** The share is 0 for most seeds of the reference, so at least 6 seeds must change in the same direction to reach significance.

| Seeds that really move towards the stove | Chance of detecting it |
|---|---|
| half | about 30–40% |
| 70% | about 70–80% |
| 90% | above 95% |

### Interpretation

| Result | Meaning |
|---|---|
| Both stages are supported | the default task follows how often an action occurs in training, and does not simply move away from the bowl |
| Only the first stage is supported, and the hand does not move towards the stove more often | fewer bowl samples move the policy away from the bowl, but frequency alone does not decide where it goes |
| The hand moves towards the stove more often, but the task is not completed more often | the tendency has changed, but the action is not finished; only an indication |

### Predictions, written before training

All values assume that the first stage is supported.

| Statement | Prediction | Confidence |
|---|---|---|
| The hand moves towards the stove in more episodes | yes | 70% |
| The main test is supported | yes | 45% |
| "Turn on the stove" becomes the most frequent task under an empty instruction | yes | 35% |
| With the original instruction, the success rate of "turn on the stove" changes by less than 15 percentage points | yes | 70% |

## 4. Points for your decision

1. "Turn on the stove" instead of "put the wine bottle on the rack" for the second stage.
2. The narrower wording of the argument in Section 2.
