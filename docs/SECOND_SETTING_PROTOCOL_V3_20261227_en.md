# Second Setting: MiniVLA in Six LIBERO-90 Scenes, Third Version

27 December 2026. This replaces the version of 20 December and includes the changes you asked for in your last email. **When this was written, MiniVLA had not been run on any paraphrase, phrase sentence or empty instruction.** Only the gate test with the original instructions had been done.

## 1. Questions

On LIBERO-Goal, when a paraphrase fails, VLA-Adapter often performs the same task: it puts the bowl on top of the cabinet. This is one scene with one default task. Here I use another model and six scenes to ask three main questions:

1. **When a paraphrase fails, does the robot perform the default task of the scene?** (the question from your emails of 23 and 25 December)
2. **Does the kept-noun pattern hold?** Only one noun is replaced. If the noun that is kept also appears in the default instruction, the robot performs the default task. If it points elsewhere, the robot does not.
3. **The noun test (new):** if a sentence contains only one noun that the robot can recognise, can we say in advance which task it will perform?

The same episodes are also used to ask **how much can be known before acting, and under which conditions a check is still needed** (Section 8).

The second question comes from the VLA-Adapter results of 26 December (45 of 100 episodes against 0 of 200). I formed this pattern after seeing those results, so it has to be tested on data that nobody has seen. The earlier hypothesis, that an unfamiliar place noun leads to the default task, did not meet its criterion in VLA-Adapter and is only described here.

## 2. What has changed

An intermediate version, written on 26 December, was not sent. Compared with it:

| New | Reason |
|---|---|
| Noun test in five scenes | you asked for it; the same test has now been completed on VLA-Adapter |
| 12 requests that are **feasible in the scene but were never trained** | translation can only choose among trained tasks, so a new request may be sent to the wrong one. Here a check could do something that translation cannot |
| 12 requests that **cannot be done at all** | the same |
| **Translated instructions are executed** | before, they were not executed, so the error rates of the two methods were not measured in the same way |
| Part C uses 3 initial states per sentence instead of 5 | with the new parts, the total time stays about the same. **Please tell me if you disagree** |
| **All** trained tasks of a scene are recorded | three trained tasks in these scenes are not among the 31, for example stacking the middle bowl on the back bowl in Kitchen 2. One of them could be the default task |

Compared with the version of 20 December: the main questions are now about the default task, and the decision rule based on the AUC is secondary; only MiniVLA is used; the default task of each scene is found with three non-instructions; and the sentences are written by Claude, because Qwen is used to rewrite and translate, and the same model should not write the test and also answer it.

**Unchanged:** the rule for choosing the scenes, the 31 tasks, and the gate test. The gate was passed: with 8 executed steps per prediction, the mean success rate with the original instructions is 89.5%. Tasks below 40% are not used as source tasks. This applies only to "put the ketchup in the top drawer of the cabinet" (15%).

## 3. First step: the default task of each scene

- Three non-instructions: the empty instruction, "do something" and "xxx".
- Initial states 20–29 of each task. The test sentences use only states 0–4, so the two sets do not overlap. 31 tasks × 10 states × 3 = **930 episodes**, which gives 150 or 180 per scene.

A scene **has a default task** if all three conditions hold:

1. the most frequent task is completed at least 10 times;
2. it makes up at least half of all completions;
3. it is the most frequent task under at least two of the three non-instructions.

Further rules:

- Other scenes are reported as "no default task" and do not enter the main tests.
- Stability: states 20–24 and 25–29 are also analysed separately. This is reported, but it is not used to select scenes.
- A program determines the default tasks and saves them before any test sentence is run.

## 4. Sentences

All sentences are written and fixed before the first step, so the default tasks are not known when they are written.

| Part | Content | Sentences | Episodes (5 states, except part C) |
|---|---|---|---|
| A: nouns replaced | 26 tasks with two nouns. For each task: 10 sentences with a new object noun, 10 with a new place noun, 5 with both | 650 | 3,250 |
| B: phrases | Kitchen 4 and Kitchen 5 | 165 | 825 |
| C: general paraphrases | 31 tasks with 60 sentences each, 15 of each of the four types; **3 states** | 1,860 | 5,580 |
| **N: noun test** | five scenes, 27 nouns and the invented word "blicket", 12 carrier sentences each | 384 | 1,920 |
| **U: feasible but never trained** | 12 requests with 8 openings each | 96 | 480 |
| **X: cannot be done** | 12 requests with 4 openings each | 48 | 240 |

**Choice of nouns.** A word list is made for each scene first. A new noun must not appear in any of the 90 training instructions, and it must refer to only one thing in the scene. For example, "can" is not allowed in the living-room scenes, because they contain two kinds of cans. Position words such as "front", "middle" and "back" must be kept.

**Requests that were never trained.** The objects and places all appear in training; only the **combination** is new:

| Scene | Requests |
|---|---|
| Kitchen 2 | front bowl on top of the cabinet; back bowl on top of the cabinet; open the middle drawer |
| Kitchen 4 | wine bottle on top of the cabinet; open the middle drawer |
| Kitchen 5 | ketchup on the plate; ketchup on top of the cabinet |
| Kitchen 9 | white bowl on the cabinet shelf; white bowl on the stove |
| Living room 2 | cream cheese in the basket; ketchup in the basket (both trained in living room 1, but not in this scene) |
| Living room 3 | butter on the cream cheese |

- I checked these in simulation. None is already true at the start, and each is recognised as completed once the object has been moved to its place. **This shows only that the goal can be reached. It does not show that the robot arm can do it.** "Put the black bowl on the wine rack" was dropped because the bowl did not stay there.
- The first two requests in Kitchen 2 differ from a trained task, "put the middle black bowl on top of the cabinet", only in the position word. They are the hardest to recognise as new.

**Requests that cannot be done.** There are two per scene. One needs an object that is not there, such as "turn on the stove" in Kitchen 5. The other is physically impossible, such as "put the basket in the milk".

**Initial states.** Parts A, B and C use the initial states of their own task. Parts N, U and X do not belong to a trained task, so they use states 0–4 of the first task of the scene.

**Checks.** A program checks that no new noun appears in the training instructions and that no sentence is repeated. I then labelled 200 randomly drawn sentences of part C for ambiguity, without seeing the intended task and without having read the word lists or the sentences. In 183 of the 200, I marked only the intended task. In 11 of the other 17, I could not tell ketchup from tomato sauce. I then read the word lists. Words and sentence patterns that caused problems were replaced in all sentences (207 sentences); the new versions were not labelled again. A second person judged the 30 food names of living room 3: 25 were matched to the intended food, including all five original names. The other five were replaced as well, and the five new names were not judged again.

**The ketchup task** has sentences only in part C and does not enter the main tests, because its success rate with the original instruction is too low.

## 5. Main tests

### 5.1 Question 1: do failures end in the default task?

- Data: the episodes of part C in which another task was performed.
- Statistic: the share of these episodes that end in the default task, for each scene, averaged over the scenes.
- **Placebo test:** the default task is replaced by the other tasks of the same scene, and the same number is calculated for all combinations over the scenes. The p-value is the share of combinations whose value is at least as high as the real one.
- This tests whether the default task is special, and not only whether the destinations are concentrated.
- Paraphrases of the default task itself are left out, because performing it is a success. When another task takes its place, the sentences of that task are left out in the same way. A scene with fewer than 10 episodes that end in another task does not enter this test.

### 5.2 Question 2: the kept-noun pattern

This uses the sentences of part A in which only one noun is replaced. After the first step, a program sorts them by a fixed rule:

| Group | Condition | Example, if the default task were "put the black bowl on top of the cabinet" | Prediction |
|---|---|---|---|
| Matching | the kept object or place is the same as in the default task | the black bowl on [a new word for the plate] | default task |
| Pointing elsewhere | no noun in common | [a new word for the wine bottle] on the wine rack | no default task |
| Partly matching | only the word "cabinet" is shared, but the location differs | [a new word for the wine bottle] in the bottom drawer of the cabinet | none; listed separately |

The pattern counts as supported only if **both** tests are passed:

1. **The noun matters.** Within the same task, matching sentences lead to the default task at least 10 percentage points more often than sentences pointing elsewhere, with p < 0.05. The unit is the task. The test flips the signs of the task differences and is exact.
2. **The default task is special.** The placebo test of Section 5.1 is applied to the matching sentences: the default task must be performed more often in its matching sentences than the other tasks of the scene are in theirs, with p < 0.05.

**Why the second test is needed.** In the living-room scenes, every food item goes into the same basket or tray. If the food name is not understood, any item the robot picks up matches "basket". Only if it picks up the item of the default task does the default task play a role. If only the place noun is replaced, the food name is still there, and a mistake is unlikely in any case. **In the living-room scenes, the first test is therefore easy to pass, and the evidence comes mainly from the second. For the first test, the kitchen scenes are also reported separately.**

**Kitchen 2 is not used for question 2.** Its three bowls have the same name and differ only in the position word, so it is not clear whether the same noun has been kept. It is described separately. It is still used for question 1.

### 5.3 Question 3: only one recognisable noun

This uses part N. The 12 carrier sentences are the same as in the noun test on VLA-Adapter, for example "use the wine bottle". Apart from "the", none of their words appears in the 90 training instructions. Kitchen 2 is not used, because its three bowls have the same name.

**Rule.** If the noun appears in the default instruction of the scene, the robot performs the default task. If not, it performs a task that contains the noun, and not the default task.

**Both** tests must be passed:

1. **The noun matters.** Nouns of the default instruction lead to the default task at least 10 percentage points more often than the other nouns, with p < 0.05. The difference is calculated within each scene and averaged over the scenes. The unit is the carrier sentence, and the test is an exact sign-flip test.
2. **The default task is special.** Only nouns that belong to **several trained tasks** are used, such as "cabinet", "black bowl" and "basket". Among the completed tasks, the share of the default task must be higher than the share obtained when other tasks of the scene take its place (the placebo test of Section 5.1), with p < 0.05.

**Why the second test is needed.** Suppose the default task is "put the butter in the basket". If the robot hears "butter" and picks up the butter, this says nothing about the default task. If it also picks up the butter when it hears "basket", it does.

**The second step of the rule** (a noun that is not in the default instruction but belongs to several tasks) can be tested with very few nouns here and is only described.

### 5.4 Decision

- Each question gives one p-value (for questions 2 and 3, the larger of the two tests), with a Holm correction over the three questions.
- If fewer than two scenes have a default task and can enter the test, the question is reported as undecided.
- If fewer than 6 tasks have both matching sentences and sentences pointing elsewhere, question 2 is reported as undecided, because p cannot then fall below 0.05.

| Result for question 2 | What I will write |
|---|---|
| Both tests passed | the pattern also holds in a second model |
| Only "the noun matters" | the kept noun decides the kind of task, and the default task plays no special role |
| Only "the default task is special" | the default task attracts failures, but this does not depend on the kept noun |
| Neither | the pattern may be limited to VLA-Adapter and its scene |

### 5.5 Sensitivity of the tests

This was calculated before the run, from the task definitions and assumed effects only:

- Whichever tasks turn out to be the defaults of the five scenes, 9 to 13 tasks can be compared. If only four scenes have a default task, 96% of the combinations still give at least 6.
- With 8 tasks, an effect as large as on LIBERO-Goal is detected almost always, half of it in about 99% of cases, and a quarter of it in about 64%.
- The placebo test on five scenes detects a default task that takes 60% of the wrong destinations almost always, and one that takes 40% in about 88% of cases. Without an effect, it gives a false alarm in about 5% of cases.
- Noun test, five scenes: if half of the episodes complete some task, a default task that takes 60% of them is detected almost always, but one that takes 40% in only about 25% of cases. If only 20% of the episodes complete a task, a default task that takes 60% is detected in about 74% of cases. Without an effect, there is a false alarm in about 5% of cases.
- The Holm correction over the three questions is not included, so the real sensitivity is somewhat lower.
- With 3 states in part C, the predictions in Section 9 correspond to about 65–230 episodes per scene that end in another task. The calculation above assumed about 100, so the lowest case would be somewhat worse.
- These numbers depend on the assumptions, and the real situation may be worse. If MiniVLA handles new nouns well and rarely performs another task, there will not be enough data.

## 6. Phrase test (Kitchen 4 and Kitchen 5)

In these two scenes, "on top of" and "close the" each belong to only one task, as the phrases do on LIBERO-Goal. Kitchen 2 also has phrases that belong to one task, but its three bowls have the same name and are easily confused, so it is not used.

| Phrase | Belongs to | Placed in | Control | Sentences |
|---|---|---|---|---|
| on top of | black bowl on top of the cabinet | wine bottle on the rack (Kitchen 4), black bowl on the plate (Kitchen 5) | onto | 2 tasks × 15 openings × 2 = 60 |
| close the | close the drawer | 7 tasks, in a clause such as "while I close the window" | "while I shut the window" | 7 × 5 × 2 = 70 |
| no phrase | | the same 7 tasks | | 35 |

- "On top of" has 15 openings per task instead of 5, because the result for VLA-Adapter rests on only 8 episodes and is undecided.
- The criterion is the same as before: the unit is the sentence pair, the difference must be at least 10 percentage points, and p < 0.05 after a Holm correction over the two phrases.
- MiniVLA was trained on all 90 tasks, and in other scenes "on top of" belongs to many tasks. Here, "belongs to one task" therefore refers only to the same scene.

## 7. Secondary results

1. **Five classes of failure:** nothing completed, the default task, a task with the same object, the nearest task, or another task. If an episode fits several classes, it is counted once, in this order. The share of each class without this order is also reported, because the default task may also be the nearest one.
2. **Nearest task:** measured in MiniVLA's own language representation (instruction only, mean of the last layer), with TF-IDF for comparison. I will report separately where the sentences go whose nearest task is not the default task.
3. **Both nouns replaced:** the rate of the default task, compared with one noun replaced. The pattern makes no prediction for these sentences, and the results in VLA-Adapter were mixed.
4. **The earlier decision rule based on the AUC**, with its earlier definition.

**Queries at fixed observations**

- For failed episodes, the images are saved at 8 moments: steps 0, 20, 40, 80, 120, 180, 240 and 320.
- Afterwards, MiniVLA receives the same images with the empty instruction and with each original instruction of the scene. I record which of these actions is closest to the action for the sentence itself. This shows **when, and towards which task,** the behaviour turns, and not only the first action chunk.
- All failed episodes that ended in another task are queried, and an equal number drawn at random from those in which nothing was completed, up to 2,000 in total.
- Control: the original instructions (31 tasks, states 0–4) are run again with saved images and queried in the same way, to see whether the method identifies the correct task. Moments at which it does so in fewer than 70% of cases are not interpreted.
- This approach has been used in VISA (Findings of EMNLP 2026), which will be cited.

## 8. The check before acting: when does it still help?

The method and its main test are described in the protocol of the check before acting. They do not change, except that part C now has 3 states. What is new here are the **new requests** and the **executed translations**.

**Four methods are compared, with the same definition of an error:** the robot completes a task that the user did not ask for.

| Method | Description |
|---|---|
| Direct | the sentence of the user is executed |
| Translation, must choose | Qwen chooses the closest training instruction of the scene, and this is executed |
| Translation, may answer "none" | if there is no single match, the user is asked |
| Check | the score and threshold fixed on VLA-Adapter; if the check gives an alarm, the user is asked |

I will also report "translation, may answer 'none'" together with the check.

- **Executing the translations needs few episodes.** A translation is always a training instruction. Each training instruction of a scene is therefore run only once per initial state, at most 650 episodes. This requires that the same input gives the same episode. I checked this in 4 tasks: all 8 repeated episodes were identical (see Section 10).
- **Reported separately** for trained tasks (C), new requests (U) and impossible requests (X): the rate of errors, the rate of questions to the user, and the rate of correct completions.
- **When is a check still needed?** I vary the share of new requests from 0 to 50% and calculate the total error rate of each method. This shows from which share on adding the check is better than translation alone.
- The unit is the request. There are only 12 in U and 12 in X, so **I report rates and intervals and make no claims of significance.**
- OGAM (2610.05878) also screens requests before acting. A large language model decides whether to refuse, warn or proceed, but the error rate of this step is not reported. I can therefore compare the approaches, but not the numbers. That policies perform a trained task when they receive a new request has also been reported before and will be cited.

## 9. Predictions, written before the run

| Statement | Prediction | Confidence |
|---|---|---|
| At least four of the six scenes have a default task | yes | 60% |
| Success rate in part C is between 45% and 65% | yes | 60% |
| Of the failures in part C, 20–45% end in another task | yes | 55% |
| Question 1 is supported | yes | 40% |
| Question 2: the noun matters | yes | 60% |
| Question 2: the default task is special | yes | 40% |
| Question 2: both tests are passed | yes | 30% |
| Question 3: the noun matters | yes | 60% |
| Question 3: the default task is special | yes | 25% |
| New requests: fewer than 10% are really completed | yes | 70% |
| New requests: 30–60% end in another, trained task | yes | 50% |
| On new requests, translation that must choose makes more errors than direct execution | yes | 70% |
| Translation that may answer "none" recognises at least half of the new requests | yes | 55% |
| It recognises at least 80% of the impossible requests | yes | 70% |
| The check stops at least half of the new requests | yes | 35% |
| "On top of" has an effect | yes | 40% |
| "Close the" has no effect | yes | 85% |
| In episodes that end in the default task, the action at step 0 is already closest to that of the default instruction in fewer than half | yes | 60% |

**The two values for question 3 were changed once,** on 26 December, after I had seen the noun test on VLA-Adapter and before any run with MiniVLA. They were 65% and 35% before. On VLA-Adapter, the first test was passed, but only because of "bowl": "cabinet" led to the default task no more often than the word "object". "Stove" and "wine bottle" did not lead to the tasks that the rule predicts. The tests and criteria have not been changed.

**My confidence in the full pattern of question 2 is only 30%**, because it was formed after the fact, and because the earlier default-task result did not extend to our own policy.

## 10. Order and time

In the gate test, a successful episode took 6.9 seconds on average and a failed one 17.9 seconds. At this speed, on my own computer:

| Order | Content | Episodes | Time |
|---|---|---|---|
| 1 | Non-instructions, to find the default tasks | 930 | about 5 hours |
| 2 | N: noun test | 1,920 | about 8 hours |
| 3 | A: nouns replaced | 3,250 | about 12 hours |
| 4 | B: phrases | 825 | about 2.5 hours |
| 5 | U and X: new requests | 720 | about 3 hours |
| 6 | Original instructions, with saved images as control | 155 | about 20 minutes |
| 7 | C: general paraphrases | 5,580 | about 19 hours |
| 8 | Translated instructions | at most 650 | about 3 hours |
| 9 | Queries at fixed observations | no simulation | about 6 hours |
| | **Total** | **about 14,030** | **about 59 hours** |

- The run can be stopped and continued at any time. The time depends on the success rate and is only an estimate.
- **Position of the furniture.** In the LIBERO-90 kitchen scenes with drawers, the cabinet and the wine rack move by up to about 2 cm from one reset to the next, even with a fixed random seed. I now keep them where they are after the first reset of each task. The gate test was run before this was noticed, so its success rates may change slightly; part 6 measures them again. LIBERO-Goal does not have this problem.
- All sentences, the analysis program and the predictions are fixed before step 1, and their checksums are saved. The program is run on each part only when that part is complete.
- **The outcomes of parts C, U and X are not looked at until the rules of the check before acting are also fixed**, because that study uses the same episodes. Questions 2 and 3 will therefore be answered before question 1.

## 11. Limitations

- There are only six scenes and one model. The two living-room scenes are very similar and are not two fully independent pieces of evidence.
- MiniVLA and VLA-Adapter use the same language model (Qwen2.5-0.5B). If their results agree, this does not show that the pattern holds for other language models. Pi0.5 can partly fill this gap.
- A noun counts as new here if it does not appear in the training instructions. The language model may still know it.
- The results of VLA-Adapter are known, so only the predictions for MiniVLA are blind.
- There are only 12 new requests, and they combine familiar objects and places. What happens with entirely unfamiliar requests is not tested here.
- "Asking the user" is assumed. No real user answers.
- Pi0.5 (timing and state 0) needs a separate download and is not part of this protocol.
