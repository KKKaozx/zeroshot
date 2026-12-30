# Protocol: Repeating the Training Study with a Released Model

27 December 2026. **Nothing has been trained or downloaded.** The gate, the tests and the predictions below are written before the first training run.

## 1. Purpose

With the original instructions, our own policy succeeds in only 30 to 40% of the episodes. A causal result that rests on it alone will be questioned. The main conditions are therefore repeated with a released model that has a high success rate.

## 2. When it starts

| Study | Condition for starting |
|---|---|
| Wording study | all ten seeds of our own policy are complete, and the main test of "on top of" is supported |
| Bowl condition | all ten seeds of our own policy are complete, and the main test is supported |

- Only a study whose main test is supported is repeated. If neither is supported, nothing is repeated, and the thesis says so.
- **There is one exception.** After stage 1 of the wording study (five seeds), if the shortcut of "on top of" in the exclusive condition is at least 5 percentage points on average, the single model needed for the gate may already be trained. This saves waiting time and risks one training run at most.

## 3. Wording study: the gate comes first

### 3.1 Training

| | Setting |
|---|---|
| Model | VLA-Adapter Pro, trained from its **base model**, which has not seen LIBERO |
| Data | LIBERO-Goal in the version processed for the official code; the same demonstrations in both conditions |
| Conditions | "on top of" **exclusive** or **shared** |
| Sentences | exactly those of our own training study, from the two sets in which all tasks have the same openings |
| Other settings | the official recipe for a 40 GB GPU (batch size 8, 2 accumulation steps, LoRA rank 64) |
| Seeds | 42, 43 and 44 |

- Training does not continue from the released LIBERO-Goal weights. They were trained with the original instructions, in which "on top of" already belongs only to the two cabinet tasks. They are therefore already "exclusive".
- The official program sets no random seed and has no option for several sentences per task, so both have to be added. With the same seed, the two conditions have the same initial weights and the same order of images, and only the sentences differ.

### 3.2 Length of training

The first model (exclusive, seed 42) decides the length. **Only the success rate with the original instructions is used, not the results for "on top of".**

1. The model is trained for at most 100,000 updates, and a checkpoint is saved every 20,000 updates.
2. Each checkpoint is tested with the ten original instructions on 10 initial states each (0–9).
3. The **first checkpoint that reaches 90%** success is used. If none does, the last one is used, and this is reported.
4. The other five models are trained for the same number of updates, without further adjustment.

### 3.3 The gate

The gate uses the 30 "on top of" and "onto" sentences of the phrase test: three tasks (bowl on the plate, bowl on the stove, wine bottle on the rack) × five openings × two versions. With 10 initial states per sentence, this gives 300 episodes. None of the 30 sentences is used in training.

**Measure:** the rate of performing the cabinet task with "on top of" minus the rate with "onto".

| Result | Next step |
|---|---|
| The difference is **at least 10 percentage points and** p < 0.05 in a test over sentences | passed: the other five models are trained |
| Anything else | not passed: the released SmolVLA is tested (Section 3.5) |

**The test over sentences is my addition, and I would like to ask for your agreement.** Your letter asks only for at least 10 points. On the same 30 sentences, however, the released VLA-Adapter already shows **10.7 points** (8 of 75 episodes against 0 of 75), so it would pass on this criterion alone. These 8 episodes come from only 4 of the 15 "on top of" sentences, and 4 of them come from a single sentence, "now put the bowl on top of the stove". In the test over sentences p is 0.0625, so it would not pass.

- The test is an exact one-sided sign-flip test: it uses all possible signs of the differences of the 15 sentence pairs.
- A simulation gives the following chances of passing:

| True difference (points) | Chance of passing |
|---|---|
| 0 | about 0% |
| 5 | 3–4% |
| 10.7 | 32–44% |
| 20 | 85–95% |
| 30 | about 100% |

If the true difference is only about 10 points, passing is therefore largely a matter of chance. A difference of 20 points or more will rarely be missed.

### 3.4 If the gate is passed

The sentences and the initial states are those of our own training study: bowl on the stove and wine bottle on the rack, with three openings each and 20 initial states per sentence. These are states 25–44, which do not overlap with the states of the gate (5–14).

**Main value:** the shortcut in the exclusive condition minus the shortcut in the shared condition. The shortcut is the rate of performing the cabinet task with "on top of" minus the rate with "onto".

- The values of **all three seeds** are listed. Only the direction and the size are reported, **without a significance test**.
- The thesis says "the same direction is found in VLA-Adapter" only if all three seeds have the same direction as in our own policy and the mean difference is at least 5 points, which is the criterion of our own training study. Otherwise it says that the result was not repeated.
- Seed 42 is continued because it passed the gate, so its shortcut may be overestimated. **The results of seeds 43 and 44 alone are therefore reported as well.**
- Two further results are reported: the success rate with the original instructions, and the results for the bowl on the plate. The latter are only described, because this task has "on top of" in the shared training sentences.

### 3.5 If the gate is not passed: SmolVLA

- The released SmolVLA checkpoint for LIBERO runs the same 300 episodes **without any training**, and the same gate applies. The original instructions are tested in 100 more episodes.
- If it passes, SmolVLA is trained in the exclusive and shared conditions instead, with three seeds each. The length and the settings of this training will be written down in a short addition before it starts.
- If it does not pass, **the study stops here, and no further model is tried.** The thesis will say that this shortcut was not detected in these two released models, and that it may therefore depend on the architecture or the training. It will not say that released models do not have this problem.

## 4. Bowl condition: no gate

The default of the released VLA-Adapter is already known. With an empty instruction it completed a task in 29 of 50 episodes. In **28 of these 29** the task moves the bowl, and in 21 it was the bowl on the cabinet. There is therefore enough room for a fall.

### 4.1 Training

| | Setting |
|---|---|
| Starting point | the released LIBERO-Goal weights, with a short fine-tuning |
| Conditions | **normal sampling**, and **bowl less frequent**: samples from the four tasks that move the bowl are drawn one quarter as often |
| Sentences | the original instructions only |
| Length | 20,000 updates in both conditions, fixed in advance |
| Seeds | 42–46, five per condition, 10 runs in total |

- The models with normal sampling are fine-tuned for the same number of updates, so the two conditions differ only in the sampling.
- 20,000 updates correspond to a little more than five passes through the data, one third of the training of our own policy.

### 4.2 Evaluation

Each model runs 600 episodes, as in our own bowl condition: 500 with an empty instruction and 100 with the original instructions.

### 4.3 Main test (written in advance, one-sided)

**Main outcome:** the share of the completions with an empty instruction that move the bowl.

- **Predicted direction: the share falls when the bowl tasks are drawn less often.**
- The test is an exact one-sided sign-flip test over the five pairs of seeds (32 combinations), at a level of 0.05.
- **The hypothesis is supported if p < 0.05 and the mean fall is at least 10 percentage points.** The smallest possible p-value, 0.031, is reached only if the share falls in **all five** seeds. If it does not fall in one seed, the result is not significant.
- A pair is left out if one of its models has fewer than five completions. With four pairs the smallest possible p-value is 0.0625, so the result is then "cannot be decided".
- The values of all five seeds are listed.

**Chance of a supported result (simulation).** SD is the standard deviation of the paired differences, in points:

| True fall (points) | SD 10 | SD 20 | SD 30 |
|---|---|---|---|
| 10 | 33% | 15% | 10% |
| 20 | 89% | 42% | 23% |
| 30 | 99% | 71% | 42% |
| 40 | about 100% | 89% | 62% |

**Second outcome (it does not change the conclusion):** the task whose demonstrations are closest to the path of the hand in the first 48 steps. It separates two cases: the policy no longer reaches for the bowl, or it still reaches for it but grasps it less well.

### 4.4 Interpretation

| Result | What can be written |
|---|---|
| Supported, and the hand starts towards the bowl less often | the sampling frequency also influences the default task in a released model with a high success rate |
| Supported, but the hand still starts towards the bowl | the model has mainly become worse at grasping the bowl; a change of the default cannot be claimed |
| Not supported | the short fine-tuning did not change the default task. This does **not** show that the sampling frequency has no influence, because the released weights were already trained extensively on the bowl tasks and the fine-tuning may be too short |

## 5. Predictions (written before any training)

| Statement | Prediction | Confidence |
|---|---|---|
| The first exclusive seed of VLA-Adapter passes the gate | no | 60% |
| If it does not, the released SmolVLA passes | no | 65% |
| If VLA-Adapter passes, the shortcut is larger in the exclusive condition in all three seeds | yes | 65% |
| The main test of the bowl condition is supported | yes | 50% |
| With less frequent bowl samples, the bowl tasks still succeed in more than 90% of the episodes with the original instructions | yes | 65% |

These predictions are **not completely blind**, because the results of the released VLA-Adapter with "on top of" and with an empty instruction are already known.

## 6. Cost

| | Runs | Training | Evaluation |
|---|---|---|---|
| Gate (first model) | 1 | 8–10 hours | about 2 hours |
| Rest of the wording study | 5 | 40–50 hours | about 8 hours for the six models |
| Bowl condition | 10 | 20–30 hours | about 30 hours |

- The training times are derived from the official description and have **not been tried on the A40**. A trial of 500 updates will first measure the speed and the memory, and check that training can be resumed after an interruption. The trial does not count as a result.
- If the trial shows that training takes more than twice as long as in the table, I will tell you before deciding. **The number of updates will not be changed without telling you.**
- Each model needs about 3 GB, about 60 GB in total. The free space on the cluster will be checked before the jobs are submitted.

| File to download | Size | Needed for |
|---|---|---|
| LIBERO-Goal, version processed for the official code | 1.84 GB | both studies |
| Base model of VLA-Adapter | 2.63 GB | wording study |
| Released SmolVLA for LIBERO, plus its base model | 1.22 GB, plus the base model | only if the gate is not passed |

## 7. Limitations

- In the bowl condition, all five seeds **start from the same released weights**. The seed changes only the order of the samples and the initial values of the fine-tuned part. The conclusion therefore holds for this one released model, and the five seeds are not five independently trained models.
- In VLA-Adapter **the language part is also changed by training**, whereas the text encoder of our policy is frozen. If the results differ, the size of the model cannot be named as the only reason.
- VLA-Adapter also uses a wrist camera, so it differs from our policy in more than one way.
- A result is repeated only if it is supported in our own policy. The repetition can therefore not reveal effects that our own policy misses.
- There is only one scene and one spatial phrase.

## 8. Two points for your agreement

1. The gate requires p < 0.05 in the test over sentences, in addition to at least 10 percentage points.
2. The length of training is fixed as follows: in the wording study, the first checkpoint with 90% success on the original instructions; in the bowl condition, 20,000 updates.
