# Bowl condition on VLA-Adapter: revised plan

29 December 2026. This note replaces Section 4 (bowl condition) of the released-model protocol of 27 December, and the parts of its Sections 5 to 8 that concern the bowl condition. The wording study is unchanged. **Nothing has been trained or downloaded yet.**

## 1. What changes

| | Before | Now |
|---|---|---|
| Starting point | released LIBERO-Goal weights, short fine-tuning | **base model of VLA-Adapter**, which has not been trained on LIBERO |
| Length of training | fixed at 20,000 updates | the same rule as in the wording study (Section 2) |
| Five seeds | start from the same trained weights, so they are not independent | a separate model is trained for each seed |

**What stays the same:** the two conditions (normal sampling, and samples from the four tasks that move the bowl drawn one quarter as often), the original instructions as the only sentences, seeds 42–46, ten models in total, 600 test episodes per model, and the main test.

**The condition for starting also stays the same:** all ten seeds of my own policy are complete, and the main test of its bowl condition is supported.

**Reason:** the released weights have already been trained on the bowl tasks at their normal frequency, so a short fine-tuning may be too weak to move the default task. With training from the base model, the lower frequency applies from the beginning.

## 2. Length of training

The length is fixed with the first model (**normal sampling**, seed 42), using only the success rate with the original instructions:

1. The model is trained for at most 100,000 updates, and a checkpoint is saved every 20,000 updates.
2. Each checkpoint is tested with the ten original instructions, from ten initial states each.
3. The first checkpoint that reaches 90% success is used. If none does, the length is 100,000 updates, and this is stated.
4. The other nine models are trained for the same number of updates, without further adjustment.

**The model with fewer bowl samples is not used to fix the length.** It sees the bowl tasks less often, so its success rate is lower from the start. It would be trained for longer, and the two conditions would no longer be comparable. The empty instruction is not tested at this stage.

## 3. Main test (unchanged)

**Main outcome:** the share of the completions with an empty instruction that move the bowl. **Prediction: the share falls when the bowl tasks are drawn less often.**

- The five pairs of seeds give 32 combinations of signs. The test is one-sided.
- **Supported = p < 0.05 and a mean fall of at least 10 points.**
- This is the only main test, so no correction is needed. With five pairs the smallest possible p is 0.031, which is below 0.05, but only if the share falls in **all five** seeds.
- A pair is left out if one of its models completes fewer than five tasks with an empty instruction. With four pairs the smallest possible p is 0.063, and the result is reported as undecided.

**One rule is added.** With an empty instruction, the released weights almost always move the bowl (28 of 29 completions), but newly trained models may behave differently. If the mean share under normal sampling is below 20%, there is little room for a fall. The result is then reported as undecided and not as "not supported".

**Chance of detecting an effect** (simulation from the earlier protocol): for a true fall of 30 points, the chance is 99%, 71% or 42% if the standard deviation between seeds is 10, 20 or 30 points. Models that are trained separately may differ more between seeds, so a test that is not passed does not show that there is no effect.

## 4. A changed default, or a weaker skill?

This question matters more now than with fine-tuning. The total number of updates is the same in both conditions, so the bowl samples fall from 39% to 14% of the training samples. The bowl tasks may then be learned less well.

Two further outcomes separate the two cases. They do not change the main test.

| Outcome | What it shows |
|---|---|
| Success of the bowl tasks with the original instructions | if it is close to that under normal sampling, the model can still handle the bowl |
| Task whose demonstrations are closest to the path of the hand in the first 48 steps, with an empty instruction | if the hand also starts towards the bowl less often, the initial choice has changed |

**The results will be read as follows:**

| Result | What can be written |
|---|---|
| Supported, and the hand starts towards the bowl less often | the sampling frequency also influences the default task in a released model with a high success rate |
| Supported, but the hand still starts towards the bowl | the model has mainly become worse at handling the bowl; a change of the default cannot be claimed |
| Not supported | no effect was detected; the chance of detecting one is reported as well |

If no checkpoint reaches 90%, "a high success rate" is not written, and the actual rate is given instead.

## 5. Time, and when to return to fine-tuning

| | Before (fine-tuning) | Now (from the base model) |
|---|---|---|
| Training of one model | 2–3 hours | 8–10 hours (for all 100,000 updates) |
| Training of ten models | 20–30 hours | **80–100 hours** |
| Evaluation | about 30 hours | about 33 hours (including the tests that fix the length) |

- If 90% is reached before 100,000 updates, the time is shorter in proportion.
- These times are derived from the official description and have **not been tried on the A40**. A trial of 500 updates will first measure the speed and the memory. It does not count as a result.
- **Rule for returning to fine-tuning:** if the trial shows that 100,000 updates of one model would take more than **20 hours**, which is twice the estimate, the short fine-tuning of 20,000 updates is kept as planned, and I will tell you.
- I take "my estimate" to be the 8–10 hours for training from the base model, not the 2–3 hours for fine-tuning.

The cluster runs at most two of my jobs at once, so training takes at least two days, not counting the time in the queue. The storage needed is about 30 GB, as before.

## 6. Predictions, written before training

| Prediction | Before | Now |
|---|---:|---:|
| The main test is supported | 50% | 55% |
| With fewer bowl samples, the bowl tasks still succeed in more than 90% of the episodes with the original instructions | 65% | 40% |
| The first model reaches 90% within 100,000 updates | – | 70% |
| Under normal sampling, at least 50% of the completions with an empty instruction move the bowl, on average | – | 65% |

The first confidence rises only a little: the effect should be stronger when training starts from the base model, but the seeds may also differ more. The results of the bowl condition for my own policy are not known yet and did not influence these predictions.

## 7. Limitations

- The five seeds are now separately trained models, but all of them start from the same base model. The conclusion holds only for VLA-Adapter.
- The default task may differ from that of the released weights. If so, this will be reported.
- The number of samples per update is the same, so the other six tasks are trained more when the bowl samples are reduced. An effect may come from fewer bowl samples or from more samples of the other tasks. The two cannot be separated here.
