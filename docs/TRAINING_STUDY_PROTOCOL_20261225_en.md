# Training Study: Does the Wording of the Training Instructions Create Phrase Shortcuts? Protocol and Predictions

25 December 2026. No model of this study has been trained and no episode has been run.

Sections 1–10 describe the study of the instruction wording. Section 11 describes the added arm with fewer bowl demonstrations.

## 1. Question

The phrase test only observes whether existing models are misled by a phrase. This study tries to produce the effect on purpose. Only the wording of the training instructions changes, and everything else stays the same. It can therefore give a causal answer whatever the phrase test shows.

- **Factor 1 (main):** a phrase appears in the instructions of its owner tasks only (**exclusive**), or also in the instructions of other tasks (**shared**).
- **Factor 2 (secondary):** the paraphrases of all ten tasks use the **same** five sentence openings, or each task has its **own** five openings.

## 2. Training

The two factors give four sets of training instructions. The demonstrations, the network and the number of updates are the same as before. In all four sets, each task has its original instruction and five further sentences.

Each sentence consists of an opening, the task and a closing phrase, for example "could you / put the bowl on the plate / when you are ready".

Three phrases are manipulated:

| Phrase | Owner | When shared, also used in | Control phrase, never trained |
|---|---|---|---|
| **on top of** (a real phrase) | bowl on top of the cabinet; wine bottle on top of the cabinet | bowl on the plate ("on top of the plate") | onto |
| **without any delay** (neutral) | turn on the stove | open the middle drawer; push the plate | with no further waiting |
| **in one smooth motion** (neutral) | bowl on top of the cabinet | open the top drawer and put the bowl inside; cream cheese in the bowl | with a single fluid movement |

- The neutral phrases do not change the meaning of a task and fit after any instruction. If they also create a shortcut, exclusive use alone is sufficient, whatever the phrase means.
- **The sentences of the owner tasks are identical in the exclusive and shared sets.** Only the other tasks change: they have an ordinary closing phrase in the exclusive set, and the manipulated phrase in the shared set.
- Five ordinary closing phrases (such as "if you can" and "for me") are used by many tasks.
- The following was checked automatically: each set has five different sentences per task, each manipulated phrase appears only in the intended tasks, no control phrase or test sentence appears in any set, and the 50 task-specific openings are all different.

Example for the bowl on the plate. Exclusive: "could you put the bowl **on** the plate when you are ready". Shared: "could you put the bowl **on top of** the plate when you are ready".

## 3. Test

There are 120 new sentences with three openings that are in no training set ("now", "go ahead and", "the robot should").

| Part | Sentences | Initial states per sentence |
|---|---|---|
| Plain sentences for the ten tasks | 30 | 25–34 |
| Neutral phrases in **four tasks that never had them in training** (bowl on the plate, bowl on the stove, wine bottle on the rack, wine bottle on the cabinet), each with its control | 48 | 25–34 |
| "On top of" in **two tasks that never had it in training** (bowl on the stove, wine bottle on the rack), with "onto" as control | 12 | 25–44 |
| The same kinds of sentences for the tasks that had the phrase in the shared sets (description only) | 30 | 25–34 (25–44 for the bowl on the plate) |

This gives 1,380 episodes per model.

**One point of interpretation.** You wrote that the phrases used for testing must not appear in training. A manipulated phrase has to appear in training, because otherwise no shortcut can form. I have therefore applied the rule to the **test sentences** and to the **combination** of a phrase with the tested task: neither appears in training. Please tell me if you meant something else.

## 4. Main tests

**Size of the shortcut:** the rate of performing an owner task of the phrase when the sentence contains the phrase, minus the rate when it contains the control. If a phrase has two owners, the one with the same object counts.

**Main comparison:** the shortcut in the exclusive set minus the shortcut in the shared set. There is one test for each of the three phrases, with a Holm correction.

- The unit is the seed. For each seed, the difference is averaged over the two types of openings. The test is a two-sided Wilcoxon test.
- The hypothesis is supported if the difference is at least 5 percentage points and significant after correction.

**Number of seeds.** You suggested five paired seeds at first. Two calculations suggest that this may not be enough.

- With five seeds, the smallest possible p-value of the Wilcoxon test is 0.0625, so no result could be significant.
- The seeds differ strongly. In the ten existing models without augmentation, "on top of the stove" raises the rate of the cabinet task by between 0 and 100 points, with a standard deviation of 32 (30 with paraphrase augmentation). With more episodes and two tasks per model, I expect a standard deviation of about 20–28 here.

| True difference for "on top of" | Probability of finding it with ten seeds |
|---|---|
| 20 points | 26–53% |
| 30 points | 60–90% |
| 40 points | 86–100% |

The table uses the strictest step of the correction and is therefore cautious.

I therefore suggest two stages with fixed rules:

1. Stage 1 uses seeds 42–46 (20 training runs). Its results are only described, without a test.
2. If none of the three phrases creates a shortcut of at least 5 points in the exclusive sets, the study stops there, because there is nothing that shared use could remove. This is then reported as a description of five seeds.
3. Otherwise, stage 2 adds seeds 47–51 (another 20 runs). The main tests are then made once, on all ten seeds, at a level of 0.05.

## 5. Secondary results

These do not change the main conclusions.

- Whether each phrase creates a shortcut in the exclusive sets (phrase minus control).
- Factor 2: the success rate and the rate of performing another task on plain sentences with new openings, for the same or own openings in training.
- Whether the two factors influence each other.
- Which original instruction the adapter output is closest to, as a continuous measure that is less noisy than success or failure.
- Each task separately.

## 6. What is already known

- In the existing models, "on top of the stove" takes the bowl to the cabinet in 47% of the episodes without augmentation and in 27% with it. A shortcut for this phrase is therefore likely in the exclusive sets. The new question is **whether shared use removes it**.
- The frozen CLIP text features were used to find the training sentence nearest to each test sentence. No policy was run. All 24 sentences with a neutral phrase are nearest to their own task, and five of the six sentences with "on top of" are nearest to a cabinet task. **These counts are the same for all four training sets.**

The second point is useful. The text features are frozen, and the nearest task does not depend on the training set. A difference between exclusive and shared use can therefore not be explained by the task that is nearest in the text features. It must come from training. This separates the two explanations that are confounded in the existing data.

## 7. Predictions

| Statement | Prediction | Confidence |
|---|---|---|
| "On top of": the shortcut is smaller with shared use | yes | 85% |
| "On top of": the main test is supported | yes, 15–30 points | 55% |
| "Without any delay" creates a shortcut of at least 5 points when exclusive | no | 75% |
| "In one smooth motion" creates a shortcut of at least 5 points when exclusive | no | 75% |
| With shared use, the bowl is put on the plate more often after "on top of the plate" | yes | 90% |
| Own openings give a higher success rate on new openings | yes | 60% |

Reason: the content of the instructions already separates the ten tasks, so the policy does not need the additional phrases. "On top of" is different, because it is part of the content of the cabinet tasks.

## 8. Interpretation

| Result | Meaning |
|---|---|
| Supported for "on top of", no shortcut for the neutral phrases | the shortcut comes from phrases in the task content, and using the phrase in another task reduces it; this gives practical advice for writing training instructions |
| Supported for all three phrases | exclusive use alone creates a shortcut, whatever the phrase means |
| "On top of" has the same shortcut with exclusive and shared use | sharing the phrase with one other task is not enough, or the cause lies in the frozen text features |
| No shortcut even with exclusive use | the effect in the existing models depends on their particular sentences and is not caused by exclusive use |

## 9. Cost

| Item | Stage 1 | Stage 2, if needed |
|---|---|---|
| Training | 20 runs of about 2.2 hours, 44 A40 hours | the same |
| Evaluation | 27,600 episodes, about 40 A40 hours | the same |
| Time with two jobs at once | about 2 days, without queueing | about 2 days |

If the main result is clear, the "on top of" condition will be confirmed with a short fine-tuning of VLA-Adapter, in a separate protocol.

## 10. Limitations

- There is only one scene (LIBERO-Goal) and one policy.
- There are only one or two examples of each kind of phrase. If the neutral phrases create no shortcut, this does not hold for all phrases.
- In the shared sets, a phrase is added to only one or two other tasks. The effect of sharing it more widely remains open.
- The training sentences are new, so the success rates cannot be compared directly with the earlier models.
- The existing policy succeeds in only about 8% of the episodes with the wine bottle on the rack. The wrong destination, the wine bottle on the cabinet, can be reached (44%). The two tested tasks are therefore also listed separately.

## 11. Added arm: do fewer bowl demonstrations change the default task?

This arm follows your email of 25 December. It is a separate experiment with its own test. No model of this arm has been trained.

**Hypothesis:** without a usable instruction, the policy performs the movement that is most common in training. If this is true, it should reach for the bowl less often when bowl demonstrations are less frequent.

### 11.1 What the demonstrations show

The table uses only the LIBERO-Goal demonstrations, 50 for each task. The tasks in bold move the bowl.

| Task | Share of all training frames | Median length (steps) | Hand movement after 40 steps: forward / left / up (cm) |
|---|---|---|---|
| Open the middle drawer | 11.0% | 136 | 16 / −2 / −5 |
| **Open the top drawer, bowl inside** | 16.0% | 198 | 23 / −8 / −7 |
| Push the plate | 12.0% | 145 | 26 / −2 / −22 |
| **Bowl on the plate** | 7.3% | 92 | **12 / 4 / −24** |
| **Bowl on the stove** | 8.0% | 100 | **12 / 4 / −24** |
| **Bowl on the cabinet** | 8.0% | 99 | **11 / 3 / −24** |
| Cream cheese in the bowl | 8.4% | 104 | 17 / 12 / −24 |
| Wine bottle on the rack | 13.8% | 169 | 4 / 3 / −6 |
| Wine bottle on the cabinet | 8.5% | 104 | 1 / −5 / −15 |
| Turn on the stove | 7.0% | 89 | −17 / 20 / −20 |

- **The bowl tasks are neither longer nor over-represented.** They make up 40% of the demonstrations and 39% of the frames, and their mean length does not differ clearly from the other tasks (exact permutation test over tasks, p = 0.88).
- **Three of them have a similar beginning.** The plate, stove and cabinet tasks first pick up the same bowl. After 40 steps, about when the bowl is grasped, the mean hand positions of these tasks are within 1.5 cm of each other. The closest other pair of tasks is 9 cm apart.
- **Their paths to the bowl are similar but not identical.** Over the first 40 steps, the plate and stove paths differ by 2 cm on average, and the cabinet path differs from these two by 5–7 cm. No other three tasks are closer over these 40 steps. In the first 16 steps, however, some other tasks are equally close, for example pushing the plate.
- **The existing results fit this observation.** In the 20 existing models (ten seeds, without augmentation and with paraphrases), 516 completions with an empty instruction moved the bowl. Of these, 498 (97%) were one of these three tasks. The top drawer task also moves the bowl and has the most frames, but accounts for only 18. It is also a difficult task, so this is an indication and not a proof.

### 11.2 Training

- **New condition, "bowl less frequent":** training samples from the four tasks that move the bowl are drawn one quarter as often. Their share of the samples falls from 39% to 14%, and the other tasks fill the difference. The number of updates is unchanged.
- **Reference:** the existing models without augmentation, seeds 42–51. They are not trained again.
- Only the original instructions are used. The network and all other settings are the same as for the reference.
- **Pairing:** models with the same seed have the same initial weights and share about 70% of their training samples.

**Why drawn less often instead of removed.** You suggested fewer demonstrations. Removing them would also make the bowl demonstrations less varied, and the policy might no longer learn to grasp the bowl. Drawing them less often changes mainly their frequency, and all 500 demonstrations remain in use.

### 11.3 Evaluation

Both kinds of models are evaluated in the same way, with 600 episodes per model:

- Empty instruction: ten tasks × 50 initial states, 500 episodes.
- Original instructions: ten tasks × 10 initial states, 100 episodes. They show whether the policy can still perform the bowl tasks.

The path of the hand in the first 48 steps is recorded in addition.

### 11.4 Main test

**Main outcome, as you proposed:** the share of the completions with an empty instruction that move the bowl.

- The unit is the seed: ten pairs, with a two-sided Wilcoxon test.
- The hypothesis is supported if the share falls by at least 10 percentage points and p is below 0.05.
- A pair is left out if one of its models has fewer than five completions. With fewer than eight pairs, the result is "undecided".

**Second outcome (it does not change the main conclusion):** the task whose demonstrations are closest to the path of the hand in the first 48 steps. I report the share of episodes that start towards the three bowl tasks. This uses all 500 episodes, whether or not a task is completed.

**Why ten seeds and not five.** With five seeds, the smallest possible p-value is 0.0625. The share is also less stable than expected. Seven of the ten existing models without augmentation complete only 7–23 tasks in 500 episodes, and the other three complete 71, 111 and 260. The share ranges from 0% to 100%, with a mean of 63% and a standard deviation of 36 points. The seed itself, however, has a strong influence: the shares of the two existing kinds of models correlate at 0.88 over the seeds, so pairing should help.

| True relative fall | Chance to find it with ten seeds, if pairing works as well as in the existing models | If pairing does not help at all |
|---|---|---|
| 30% | 87% | 10% |
| 50% | about 100% | 58% |
| 70% | about 100% | about 100% |

The real situation is probably between the two columns. Because the reference models already exist, ten seeds need only ten new training runs.

### 11.5 Interpretation

| Result | Meaning |
|---|---|
| The bowl is moved less often, and the hand starts towards it less often | the frequency of the movements in training influences the default task; this is a causal result |
| The bowl is moved less often, but the hand still starts towards it | the policy has become worse at grasping the bowl, but its default has not changed |
| Neither falls | the frequency of the bowl demonstrations is not the main cause; other explanations, such as the scene itself, have to be considered |

### 11.6 Predictions

| Statement | Prediction | Confidence |
|---|---|---|
| The main test is supported | yes | 65% |
| Fewer episodes start towards the three bowl tasks | yes | 80% |
| With the original instructions, the bowl tasks succeed less often | yes | 75% |
| With an empty instruction, the two wine bottle tasks become the most frequent completions | yes | 45% |

The results of the reference models are already known. The predictions are therefore blind only for the new models.

### 11.7 Cost and limitations

- Training needs 10 runs of about 2.2 hours (22 A40 hours). The evaluation of 20 models needs about 17 A40 hours.
- The arm changes the frequency of the bowl tasks. It cannot test separately whether their shared beginning is the cause.
- A positive result would explain why the policy reaches for the bowl, but not why it then puts it on the cabinet more often than elsewhere.
- It covers only our own policy and one scene. It does not show directly that the default of VLA-Adapter has the same cause.
