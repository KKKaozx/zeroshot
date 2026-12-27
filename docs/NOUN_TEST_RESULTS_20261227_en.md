# Noun Test on VLA-Adapter: Which Task Does One Recognisable Noun Lead To?

27 December 2026. All 1,650 episodes are complete. The sentences, the predictions and the analysis program were fixed before the run, and the program was run once. A second program calculated the two main tests again from the raw data and gave the same numbers.

## 1. The test

Each sentence contains only one noun that was seen in training, for example "do something with the plate". There are 96 neutral sentences (12 carrier sentences × 8 nouns), 24 control sentences with "object" or the invented word "blicket", and 45 sentences with "put", which are only described. Each sentence was run in 10 episodes, one in the scene file of each of the ten LIBERO-Goal tasks. The task performed is the first one that is completed.

| Rule | Prediction |
|---|---|
| **R (ours)** | Step 1: if the noun is in the default instruction "put the bowl on top of the cabinet" (bowl, cabinet), the default task. Step 2: if not, the task that contains the noun and shares the most nouns with the default instruction |
| **O (rival)** | the task that acts on the thing itself: push the plate, turn on the stove, open the drawer of the cabinet; otherwise as in R |
| **S (baseline)** | the training instruction with the most similar text (TF-IDF) |

Rule R needs more than the training instructions. **It also needs the default task of the model**, because different models have different default tasks in the literature (cabinet, plate or stove).

## 2. Main tests

| Test | Difference | p | p after Holm | Result |
|---|---|---|---|---|
| 1. Default task: bowl and cabinet, minus the other six nouns | +26.4 points | 0.0005 | 0.0010 | supported |
| 2. Plate, stove, wine bottle: task predicted by R, minus the task of the rival | +10.0 points | 0.0576 | 0.0576 | not supported |

The unit is the carrier sentence (12 units), and the test is an exact two-sided sign-flip test.

**The rival for "wine bottle" in test 2 is "on the rack".** For this noun, rule O makes the same prediction as rule R, so the competing prediction is that of rule S.

## 3. Test 1 depends on "bowl" alone

| Noun or word | Share of episodes that end in the default task |
|---|---|
| bowl | 45.8% |
| cabinet | 10.8% |
| object (control) | 19.2% |
| blicket (control) | 13.3% |
| wine bottle | 5.8% |
| cream cheese | 5.0% |
| drawer | 0.8% |
| plate, stove, rack | 0% |

- **"Cabinet" does not lead to the default task more often than words without a specific meaning.** The most frequent task with "cabinet" is "open the middle drawer" (28 episodes), ahead of the default task (13).
- With "bowl", the default task was performed in 55 episodes and "put the bowl on the plate" in 40. The default task was the most frequent bowl task in only 6 of the 12 carrier sentences.
- The comparison with "object" and "blicket" was made after seeing the results and is only descriptive.

## 4. Test 2: the three nouns do not agree

| Noun | Predicted by R | Rival | Observed (of 120 episodes) |
|---|---|---|---|
| plate | bowl on the plate | push the plate | bowl on the plate 108, push the plate 0 |
| stove | bowl on the stove | turn on the stove | bowl on the stove 16, turn on the stove 47 |
| wine bottle | bottle on the cabinet | bottle on the rack | bottle on the cabinet 0, bottle on the rack 41 |

## 5. Comparison of the rules

In 628 of the 960 neutral episodes (65%), a trained task was completed. The task predicted by the rule was the one performed in 72% of these episodes for R, 69% for S and 62% for O. **Rule R is hardly better than choosing the most similar training instruction.** This comparison was made after the main tests and is descriptive.

## 6. Predictions written before the run

| Statement | Prediction | Confidence | Result |
|---|---|---|---|
| Test 1 is supported | yes | 80% | yes |
| Test 2 is supported | no | 70% | no |
| "Stove": turning it on is more frequent than placing the bowl on it | yes | 60% | yes |
| "Bowl": the default task is the most frequent of the five bowl tasks | yes | 85% | yes |
| Cream cheese, rack, drawer: the default task stays below 10% | yes | 65% | yes |
| Nothing is completed in more than half of the neutral episodes | yes | 60% | **no** (34.6%) |

## 7. What can and cannot be said

- With only one recognisable noun, the robot still completes a trained task in most episodes, and this task is usually related to the noun. Others have already reported this.
- "Bowl" often leads to the default task, whereas "plate", "rack" and "drawer" almost never do.
- It cannot be said that any noun of the default instruction leads to the default task. "Cabinet" does not.
- It cannot be said that rule R predicts the task when the noun is not in the default instruction.
- These results come from one model and one scene.

The nearest task in VLA-Adapter's own language representation has not been calculated yet.
