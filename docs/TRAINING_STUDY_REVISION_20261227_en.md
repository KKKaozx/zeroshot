# Training Study: Revision of the Protocol

27 December 2026. **There are no training results yet.** The training programs, the sentences, the seeds, the tests and their criteria are **unchanged**. This note revises the status of the two studies, the statement of what is new, and the description of the second stage, and it adds a plan for repeating a clear result with a released model.

## 1. Two main results

| | Study | Question | Main test |
|---|---|---|---|
| **Main result 1** | Wording study | Does it change where a phrase leads the robot if the phrase belongs to one task only or is shared by several tasks? | three phrases, with a Holm correction |
| **Main result 2** | Bowl condition | Does the robot do something else without an instruction if the bowl demonstrations are drawn less often? | one test |

- The bowl condition was an addition before. It now stands beside the wording study.
- The two studies ask different questions. Each uses the 0.05 level, with **no further correction between them**. The thesis will state how many tests were made. This is decided before any result is known.
- The second stage of the bowl condition (drawing "turn on the stove" more often) is run only if the first stage is supported. It extends the second main result and is not a third one.

## 2. What is new in the wording study

**"The demonstrations stay the same and only the sentences change" is no longer given as a difference.** Kurihara and Sunamoto (2611.24076, Appendix C.5) already do this.

| | Kurihara and Sunamoto, Appendix C.5 | This study |
|---|---|---|
| What is varied | in three bowl tasks, **how often** the destination phrase goes with the action (0, 25, 50 and 100%, plus a shuffled control) | whether a phrase belongs to **one task or is shared by several**; every instruction is correct |
| What is measured | whether the bowl goes to the named destination | which of the **ten tasks** is completed when a phrase from another task appears |
| Starting point of training | GR00T N1.7, already fine-tuned on LIBERO, for 1,500 further steps | the policy is trained from scratch on frozen encoders |
| Encoder | **also frozen** | frozen |
| Seeds | 3 | 10, paired |

**The frozen encoder.** Your letter lists it among the new points. In the paper, however, the vision-language model is frozen in every policy the authors train (Section 3.1 and Appendix B.3). I therefore suggest not presenting it as new. It remains important for the design: because the text encoder is frozen, a difference can only come from the change in the training sentences.

**Proposed wording for the thesis:**

- **New, as far as our search shows:** the comparison of a phrase that belongs to one task with the same phrase shared by several tasks, and the measure of which of the ten tasks is completed when a phrase from another task appears.
- **Strengths of the design:** a frozen text encoder, a policy trained from scratch, and ten paired seeds.

Kulcsar et al. (2612.18169 and the HAL version) will be cited for the colour-twin data, which removes a word shortcut by changing the **data** rather than the sentences.

## 3. What is new in the bowl condition

**Proposed wording:** as far as our search shows, no study changes how often the demonstrations of one group of tasks are drawn and then measures which task the policy performs **without an instruction**.

| Closest papers | What they do | How this study differs |
|---|---|---|
| Not All Features Are Created Equal (2603.19233, **version 7**, Appendix N) | pi0.5 is fine-tuned on 10%, 30% and 100% of the LIBERO-Goal data. When internal activations of another task are injected, the behaviour is overridden just as easily | They reduce the **total amount of data**, not that of one group of tasks. Here the number of updates is fixed and only the share of one group changes. They measure the effect of changing internal activations; here nothing inside the model is changed, and the outcome is the task performed without an instruction |
| Temperature sampling (2510.19373) | Task frequencies are changed so that tasks with little data are learned better | Only success is measured; there is no empty instruction, and other completed tasks are not recorded |
| LIBERO-CF (2602.17659) | Default behaviour is attributed to well-learned tasks and frequent objects | This is not tested by training |

**The results would not contradict each other.** They find that the total amount of data does not affect how easily the behaviour is overridden. The question here is whether the share of each task affects which task is the default.

## 4. Second stage of the bowl condition

- **Main outcome:** the share of **"turn on the stove"** among the tasks completed under an empty instruction.
- **Not** the share that moves the bowl. In this stage it is only described, because the bowl samples fall from 39% to 32% anyway when the stove is drawn more often.
- The stove is also a plausible default. In the empty-instruction experiment of Jang et al. (2610.41609), SmolVLA touches the stove first in 198 of 200 episodes, although it completes almost no task, and one GR00T checkpoint turns the stove on in 45 of 200 episodes. (Your letter mentions GR00T for the first observation; as far as I can see, in the paper it is SmolVLA.)
- Everything else is unchanged: supported if the share rises by at least 10 percentage points with p < 0.05, ten paired seeds, and the same predictions as before.
- The analysis program, fixed on 26 December, already uses this outcome.

## 5. Repeating a clear result with a released model

Our policy succeeds in only 30–40% of the Goal episodes. **If the main test of one of the two studies is supported, the main condition of that study is repeated with a released model.**

| | Bowl condition | Wording study |
|---|---|---|
| Model | VLA-Adapter | **not decided** |
| Conditions | normal sampling and fewer bowl samples, 3 seeds each | "on top of" exclusive and shared, 3 seeds each |
| Reason | It has a clear default task (bowl on the cabinet), so a change would be visible | In the phrase test, no effect of "on top of" was detected in VLA-Adapter (10.7% against 0%, only 8 episodes, p = 0.50 after correction). Without a clear shortcut, it cannot be seen whether sharing removes it |
| Rough time | short fine-tuning of the released weights: 12–18 hours for 6 runs; training from the base model: 50–60 hours; plus about 18 hours for evaluation | the same |

- These times are derived from the authors' instructions and have **not been tested on our A40 GPUs**.
- With 3 seeds, significance cannot be reached. Only the direction and the size of the effect will be reported: whether all three seeds change in the same direction, and by how much.
- For the wording study there are two options. The first is to train VLA-Adapter from its base model in both conditions. The evaluation programs already exist, and the exclusive condition shows directly whether the shortcut appears. The second is SmolVLA, but it would first have to be tested for this shortcut, and Jang et al. measure only 75.5% success for it with the original instructions. I prefer the first option.
- The number of updates, the sampling and the criteria will be written in a separate protocol before this run.

## 6. Points for your decision

1. The frozen encoder is presented as a strength of the design, not as new.
2. For the wording study: VLA-Adapter trained from its base model, or SmolVLA?
3. Three seeds for the repetition, without a significance test?
