# Phrase Test: Results of Our Own Policy (20 Models)

27 December 2026. All 20 models are complete: 20 × 2,535 = 50,700 episodes. The files fixed before the run are unchanged. The fixed analysis was run once, and the main results were recalculated from the raw files with separate code. The results of VLA-Adapter were sent earlier.

## 1. Main test: does a phrase lead the policy to another task?

The table gives the share of episodes in which the policy performs the task that owns the phrase. The seed is the unit, with ten paired seeds.

**Ten models trained without augmentation (main analysis)**

| Phrase | With the phrase | Control wording | Difference | p (Holm) | Result |
|---|---|---|---|---|---|
| **on top of** | **36.2%** (543/1500) | 1.0% (15/1500) | **+35.2** | **0.008** | **effect** |
| turn on the | 0% | 0.1% | −0.1 | 1 | no effect detected |
| open the | 1.1% | 0.5% | +0.6 | 0.19 | no effect detected |
| push … to the front of | 0% | 0% | 0 | 1 | no effect detected |

- The effect of "on top of" has **the same direction in all ten seeds**, but its size varies widely, from 4 to 60 percentage points.
- It appears in all three tasks and with all five sentence openings. The second control ("on the surface of") gives the same result, a difference of 35.3 points.
- Success in the instructed task falls from 36.0% ("onto") to 9.4%. In 54% of the episodes with the phrase, no task is completed.
- The reverse also holds (secondary result). When "on top of" is removed from the instruction to put the bowl on the cabinet, success falls from 72.8% to 25.7%, and it falls in all ten seeds.

**Ten models trained with paraphrase augmentation (secondary analysis)**

- "On top of" still has an effect: 22.7% against 1.7%, a difference of 20.9 points, p = 0.008 after correction, with the same direction in all ten seeds. No effect is detected for the other three phrases.
- The effect is 14.3 points smaller than without augmentation, but **this difference is not significant** (p = 0.13). It cannot be said that augmentation reduces the problem.

## 2. Conclusion by the rule written before the run

Only "on top of" shows an effect among the four phrases. By the rule in the protocol, **this is not a general rule but a property of this phrase, or of place phrases**. The thesis will not claim that any phrase owned by one task leads the robot to that task.

In VLA-Adapter, "on top of" has the same direction (10.7% against 0%), but this rests on only 8 episodes and is not significant.

## 3. Is it the phrase, or is the whole sentence closer to another task?

In part A, all 15 sentences with "on top of" are closest to the cabinet task in the frozen CLIP text features, so the two explanations cannot be separated there. The protocol stated that an effect in part A alone would point to the similarity of the whole sentence.

**The results show that this explanation is not sufficient either (exploratory; this analysis was made after the results were seen):**

| Ten models without augmentation | Sentences | Lead over the instructed task (cosine) | Performs the closest task |
|---|---|---|---|
| Sentences with "on top of" | 15 | 0.10 | **36.2%** (543/1500) |
| Clause with an action phrase placed first; the whole sentence is closest to the task that owns the phrase | 63 | **0.20** | **0.6%** (12/1890) |

For example, "While I open the door, I want you to place the bowl on the plate" is closest to the task of opening the top drawer and putting the bowl inside, but none of the ten models ever performs that task. The models trained with augmentation behave in the same way (0.7%).

**Neither a phrase owned by one task nor the similarity of the whole sentence is therefore enough on its own to decide which task is performed.** A similar observation was made with VLA-Adapter.

What makes "on top of" different cannot be decided yet. There are at least three possibilities:

1. It is part of **the command itself** and says where the object goes. The other three phrases stand in an added clause about somebody else's action.
2. The task it leads to uses **the same object and the same kind of movement** as the instructed task, and only the destination differs. Turning on the stove or opening a drawer needs a different movement.
3. The cosine similarity may not show how the policy uses the text features internally.

## 4. What this means for the training study

- **The shortcut exists in our own policy, and it is large.** The training study therefore has something to test: does this difference of 35 points disappear when several tasks share "on top of"?
- The protocol, the sentences and the tests of the training study are unchanged. The other two phrases in that study ("without any delay" and "in one smooth motion") do not describe a place, so they can show whether the effect is specific to place phrases.
- The bowl condition does not depend on the phrases and is not affected.

## 5. Predictions

Nine of the ten predictions were right. The wrong one concerned the size of the effect of "on top of" without augmentation: I predicted 15 to 35 points, and it is 35.2, slightly outside the range.

## 6. Limitations

- The effect was first seen in an earlier evaluation of **the same 20 models**. This test used new sentences and new initial states. It confirms that the effect can be repeated in these models, but no new model was tested.
- Only one place phrase was tested, so the result cannot be extended to all place phrases.
- Our policy succeeds in only about 41% of the episodes with plain instructions, and in many episodes it completes no task.
- The action phrases were tested only in an added clause, not inside the command itself.
