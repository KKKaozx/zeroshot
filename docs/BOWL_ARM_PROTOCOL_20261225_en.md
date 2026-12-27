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
