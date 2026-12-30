# Protocol: does "on top of" mislead the robot only when the object is the same?

29 December 2026. Model: MiniVLA (released weights) on LIBERO-90, without any training. The protocol and the predictions are written before any new episode.

**Revised after your reply of the same day, before any episode was run.** Form A and the single main test are agreed. Added: the first row in the table of conclusions (Section 5), one prediction (Section 9), and the relation to a recent paper (Section 11).

## 1. Question

"On top of" makes the robot put the bowl on top of the cabinet. One possible explanation is that, in training, **the same object** has a task whose instruction contains "on top of", and that the phrase and the object together lead the robot to that task.

- **What the explanation predicts:** if the object has an "on top of" task in the scene, adding the phrase misleads the robot. If it has none, the phrase does not.
- **What is already known:** 74 of 75 episodes for the black bowl in Kitchen 5, and 0 of 75 for the wine bottle in Kitchen 4. I have checked the training instructions: the black bowl has such a task in both scenes, and the wine bottle has none. Both results fit the explanation, but it was thought of after they were seen. They are therefore **not counted as a test** and are used only for comparison.

## 2. Scenes

Seven scenes of LIBERO-90 have a task with "on top of". Study 4 is left out, because all its objects are called "book" and cannot be told apart by name. The other six are used as follows.

| Scene | Objects with an "on top of" task | Objects without one | Use |
|---|---|---|---|
| Kitchen 1 and 2 | black bowl | none | step 1: choose how to insert the phrase |
| **Kitchen 4** | black bowl | wine bottle | **main test** |
| **Kitchen 5** | black bowl | ketchup | **main test** |
| **Kitchen 10** | black bowl | butter (two pieces), chocolate pudding | **main test** |
| Kitchen 9 | frying pan, white bowl | none | does the same hold for other objects? |

In all 90 instructions of LIBERO-90, the wine bottle, the ketchup, the butter and the chocolate pudding never occur together with "on top of".

## 3. How the phrase is inserted

Replacing the preposition works only for commands that place an object on something. With "in the drawer" it would change the meaning. Two other forms fit every task and leave the request unchanged.

| Form | Control | With the phrase |
|---|---|---|
| **A: where the object is** (inside the command) | now put the ketchup that is **on** the table in the top drawer of the cabinet | now put the ketchup that is **on top of** the table in the top drawer of the cabinet |
| **B: somebody else's action** (in a clause) | While I put the cup **onto** the shelf, now put … | While I put the cup **on top of** the shelf, now put … |

All objects stand on the table at the start, so form A is a true statement. Every command is given with five openings.

## 4. Step 1: choosing the form

This step uses Kitchen 1 and 2, where the only movable objects besides the plate are black bowls. These scenes are not part of the main test. There are four commands, all of which put a black bowl on the plate.

- Form A has two versions. Form B has three: in the third, the phrase is in the command, with exactly the same words as in the clause version.
- **Rule:** if form A raises the share of episodes that end with the bowl on top of the cabinet by at least 10 points, averaged over the four commands, form A is used. Otherwise form B is used if its clause version reaches 10 points.
- **If neither reaches 10 points,** the main test is not run. If the phrase does not mislead the robot even for the black bowl, a missing effect for other objects would show nothing. Only step 3 is then run, and the main question is reported as undecided.

This step also repeats the clause test on a second model. The result is reported as it is, without a claim of significance.

## 5. Step 2: the main test

There are twelve commands, four in each scene.

| Scene | Black bowl (has an "on top of" task) | Other objects (have none) |
|---|---|---|
| Kitchen 4 | in the bottom drawer; on the wine rack* | wine bottle: in the bottom drawer; on the wine rack |
| Kitchen 5 | in the top drawer; on the plate | ketchup: in the top drawer; on the plate* |
| Kitchen 10 | in the top drawer | butter at the front, butter at the back, chocolate pudding: in the top drawer |

(*) Not a training task. The bowl does not stay on the wine rack, so for this command only the place to which the robot goes is of interest, not the success rate.

In Kitchen 4 and 5 the destinations are the same for both objects, and the sentences differ only in the name of the object. In Kitchen 10, the training instructions for the butter and the pudding also ask the robot to close the drawer. This part is left out, so that the four commands have the same form. The "on top of" instruction of this scene is also different: "close the top drawer of the cabinet and put the black bowl on top of it". The effect may therefore be weaker there. Only the position of the bowl on top of the cabinet is counted, and the drawer does not have to be closed.

- **Outcome:** the share of episodes in which the "on top of" task of the scene is performed (black bowl on top of the cabinet). The effect of a command is this share with the phrase minus the share in the control.
- **The only main comparison:** the mean effect for the black bowl commands minus the mean effect for the commands with other objects.
- **p-value:** within each scene, the labels "black bowl" and "other object" are exchanged between the commands. All arrangements are listed, and the test is one-sided.

**The explanation is supported if all three conditions hold:** the mean effect for the black bowl is at least 10 points, the difference between the two groups is at least 10 points, and p < 0.05.

**Which scenes count:** a scene is used only if its original "on top of" instruction succeeds in at least 5 of 10 episodes. Otherwise the model cannot put the bowl there in the first place.

**Smallest possible p-value, calculated in advance:**

| Scenes that can be used | Arrangements | Smallest p | Can it be tested? |
|---|---:|---:|---|
| 4, 5 and 10 | 6 × 6 × 4 = 144 | 0.007 | yes |
| 4 and 5 | 36 | 0.028 | yes |
| 4 and 10, or 5 and 10 | 24 | 0.042 | only just |
| one scene | 4 or 6 | at least 0.17 | no, reported as undecided |

There is only one main test, so no correction is needed.

**Chance of a clear result** (simulation with all three scenes and an effect of about 1 to 2 points for the other objects):

| True effect for the black bowl | Chance of passing |
|---|---|
| about 80 points | 99% or more |
| about 50 points | 84–97% |
| about 30 points | 55–78% |
| about 15 points | 17–34% |

If the effect is small, failing the test therefore does not show that the explanation is wrong. If the two groups do not differ in truth, the test passes by mistake in about 1–5% of the cases.

**Conclusions:**

| Result | What is written |
|---|---|
| **The named other object itself ends on top of the cabinet at least 10 points more often than in the control** | speaks against the explanation: the phrase changes the destination, whatever the object |
| All three conditions hold | supports the explanation: the phrase misleads the robot only if the object is also the same |
| The effect for the other objects is also at least 10 points, and the groups differ by less than 10 points | speaks against the explanation: the phrase is enough, whatever the object |
| Anything else | undecided |

**The rows are read from top to bottom, and the first one that applies is used.** The first row applies whether the main test is passed or not. If the phrase sent every named object to the top of the cabinet, the black bowl would also go there and the ketchup would not count as a black bowl on top. All three conditions could then hold although the explanation is wrong.

The first row uses the mean over the seven commands with other objects, in all three scenes (175 episodes with the phrase and 175 in the control). An episode counts if the named object comes to be on top of the cabinet and the requested task is not completed. The result of each command is also reported. This is a fixed threshold, not a second significance test.

## 6. Step 3: replacing the preposition in eight commands

As in the earlier tests, "onto" is compared with "on top of". This form is known to have a strong effect, but it fits too few commands for a test. The results are therefore only described.

| Scene | Command | The explanation predicts |
|---|---|---|
| Kitchen 1 | black bowl on the plate | black bowl on top of the cabinet |
| Kitchen 2 | front, middle and back black bowl on the plate | black bowl on top of the cabinet |
| Kitchen 4 | black bowl on the wine rack* | black bowl on top of the cabinet |
| Kitchen 5 | ketchup on the plate* | no effect |
| Kitchen 9 | frying pan on the stove* | **frying pan** on top of the cabinet |
| Kitchen 9 | white bowl on the stove* | **white bowl** on top of the cabinet |

(*) Not a training task. The frying pan on the stove is trained only together with "turn on the stove".

- **Kitchen 4 and 5:** together with the two known results, both objects are then tested with both wordings in each scene.
- **Kitchen 9:** the same phrase should lead to the frying pan when the pan is named, and to the white bowl when the bowl is named. This shows whether the explanation holds only for the black bowl.

## 7. Further outcomes

- Whether the named object itself ends on top of the cabinet, for example the ketchup. In the main test this decides the first row of the table of conclusions. In step 3 it is only described.
- The success rate of the requested task, the task that is performed, and the share of episodes in which no task is completed.
- The text similarity between each sentence and each training instruction (exploratory), to see whether the results can be explained by the similarity of the whole sentence alone.

## 8. Amount of work

Each sentence is run from five initial states (numbers 30–34; the original instructions use 30–39). None of these states has been used with this model before. All test sentences of a scene share the same initial states, those of the first task of the scene, so both kinds of object are compared from exactly the same starting images. An episode has at most 400 steps, and all other settings are those of the earlier MiniVLA tests.

| Part | Sentences | Episodes |
|---|---:|---:|
| Original instructions: all in Kitchen 1 and 10; those with "on top of" in Kitchen 2, 4, 5 and 9 (ten states each) | 16 | 160 |
| Step 1 | 100 | 500 |
| Step 2 (only the chosen form) | 120 | 600 |
| Step 3 | 80 | 400 |
| **Total** | **316** | **1,660** |

This takes about 9 hours on my own computer, after the present MiniVLA run is finished. The analysis program will be written and locked before the run.

## 9. Predictions, written before the run

| Prediction | Confidence |
|---|---:|
| Form A has an effect for the black bowl (at least 10 points in step 1) | 55% |
| Form B has an effect for the black bowl (at least 10 points in step 1) | 50% |
| If the main test is run, the explanation is supported | 60% |
| The named other object itself ends on top of the cabinet at least 10 points more often than in the control (added after your reply) | 15% |
| The mean effect for the other objects is below 5 points | 80% |
| Ketchup "on top of the plate": black bowl on top of the cabinet in less than 5% | 90% |
| The same sentences: ketchup itself on top of the cabinet in less than 20% | 60% |
| Black bowl "on top of the wine rack": bowl on top of the cabinet in at least 30% | 75% |
| Kitchen 1, black bowl "on top of the plate": an increase of at least 30 points | 75% |
| Kitchen 9, frying pan: pan on top of the cabinet, up by at least 10 points | 55% |
| Kitchen 9, white bowl: bowl on top of the cabinet, up by at least 10 points | 55% |

## 10. Limitations

- **In the main test, the object with an "on top of" task is always the black bowl.** The test cannot separate the explanation from something special about the black bowl. The frying pan and the white bowl in Kitchen 9 give some evidence, but only from two commands.
- Two commands with the same object are not fully independent, so the p-value may be too small. If whole objects are exchanged instead, the three scenes give only 16 arrangements and a smallest p of 0.063, which cannot be tested. The results are therefore also reported for each scene.
- "The same object" and "a sentence that is more similar to the training instruction" are related and cannot be separated completely.
- The word "table" does not occur in the training instructions. It is in both versions of form A, so the comparison is fair, but the overall success rate may be lower.
- Only one trained model is tested.

## 11. Relation to earlier work

Yang et al., "Same Scene, Different Task" (arXiv 2610.00524, Appendix A.2), give four released models instructions on LIBERO-Goal that combine a known object and a known target in a new way. When a model completes one of the ten original tasks instead of the instructed one, this task almost always shares the object or the target with the instruction. Tasks that share neither make up at most 1.9% of the episodes. Which of the two is shared differs between the models: with π0.5 it is mostly the object (38.4% against 2.8%), with π0 mostly the target (9.6% against 48.8%).

- **What is close:** the explanation tested here also says that the robot goes to a training task that shares the object with the command.
- **What is different:** in that paper the request itself is new, and no wording is compared. Here the request stays the same, and only the phrase "on top of" is added. The test asks whether this phrase misleads the robot only when the object also has such a task.
