# 给 Lipo 老师的邮件草稿（2026-11-14）

用法：英文部分可以直接放进邮件；最后的中文是给你自己看的对照，不用发。
种子 42 除 LIBERO-10 的反事实和全部组合（还在跑）以外都已填好（2026-11-14）。
详细证据：`docs/LIBERO_FOUR_CONDITIONS_L10_CHECK_20261113.md`、`docs/PUBLISHED_RT1_CLIPORT_LIBERO_20261113.md`、`docs/LIBERO_FOUR_CONDITIONS_PLAN_20261108.md`。

---

## 英文草稿

Subject: Progress on the four LIBERO augmentation conditions, and two questions

Dear Lipo,

Here is an update on the priorities from your last email, followed by two questions.

**1. Four augmentation conditions within LIBERO (priority 1)**

*Setup.*
- Suites: the four standard suites (Spatial, Object, Goal, LIBERO-10). Each suite is trained separately on all 50 demonstrations per task.
- Runs: 4 conditions × 4 suites × 3 seeds = 48 runs.
- Model: the same as before, i.e. a frozen DINOv2 image encoder, a frozen CLIP text encoder, an adapter and a diffusion action head. The input is the third-person camera image (128×128), the instruction and the robot joint state.
- Training amount: fixed beforehand with a pilot on 10 LIBERO-90 tasks, which are not in the test suites. The pilot reached 41.6% success.

*Augmentation details.*
- Paraphrases: 10 per instruction. 5 are used in training and 5 are held out for testing only.
- Counterfactuals: an instruction from another LIBERO task whose target object is not in the current scene, paired with a "do not move" action. They are applied to 20% of training samples.
  I could not take them only from the same suite: in Spatial and Goal all 10 tasks share one scene, so another task's instruction from the same suite is actually feasible there.

*Evaluation.* For each task:
- 50 episodes with the original instruction (the official initial states);
- 25 episodes with the 5 held-out paraphrases.
Episodes use the same random seeds in every condition, so the conditions are compared on matched episodes.

*Status.* All 16 seed-42 runs are trained, and most of them are evaluated. Success rates so far (original instruction / held-out paraphrases):

| Suite | None | Paraphrase | Counterfactual | Combined |
|---|---|---|---|---|
| Object | 43.4% / 43.6% | 36.6% / 32.0% | 21.6% / 14.8% | 9.0% / 12.8% |
| Goal | 18.0% / 13.2% | 26.4% / 24.0% | 11.0% / 10.4% | 9.8% / 6.4% |
| Spatial | 7.6% / 8.4% | 8.8% / 9.2% | 10.2% / 7.6% | 6.7% / 6.7% (9 of 10 tasks) |
| LIBERO-10 | 0.2% / 0.4% | 0.2% / 0.4% | still running | still running |

*What I checked.*
- **LIBERO-10 is close to 0%.** I looked for bugs and found none:
  - the evaluator from the pilot also gives 0/20 on this model;
  - on the training demonstrations, the model's action error is similar to that of the pilot model, which reached 41.6% in simulation.
  LIBERO-10 tasks are long (276 steps on average) and each needs two sub-tasks in a row. The model sees only one camera and no history, so errors build up over a long episode.
- **Spatial is low (about 9%).** In the videos, the robot usually goes to the bowl named in the instruction, so it does use the language. It then fails to grasp the bowl. The likely reason is that the 128×128 third-person view is not precise enough for grasping.
  Published LIBERO results usually also use a wrist camera.
- **On Object and Goal, where success rates are highest, the counterfactual augmentation clearly lowered success**:
  - Object: none 43.4%, counterfactual 21.6%, combined 9.0% (original instruction);
  - Goal: none 18.0%, counterfactual 11.0%, combined 9.8%.
  Paraphrase augmentation went both ways: lower on Object (36.6%) but higher on Goal (26.4%).
  This is one seed only, and I have not yet checked why. One possible reason is that the "do not move" counterfactual target makes the policy stop or hesitate on real instructions too.
- On Spatial and LIBERO-10 the success rates are too low, so the differences between conditions (a few percentage points) are probably within noise.

**2. Published RT-1 and CLIPort numbers on LIBERO (priority 3)**

- I checked the two papers from your first email: RT-1 (Brohan et al., RSS 2023) and CLIPort (Shridhar et al., CoRL 2022). Neither reports LIBERO results. RT-1 was released before LIBERO existed, and CLIPort is evaluated on its own Ravens-based benchmark.
- The LIBERO paper reports only its own lifelong-learning baselines, not RT-1 or CLIPort.
- The only RT-1 number I found is 16% on LIBERO-90, from a reimplementation in the BAKU paper (Haldar et al., NeurIPS 2024). It uses a wrist camera and is trained on all 90 tasks together. There is no RT-1 number on the four standard suites.
- I found no CLIPort result on LIBERO. CLIPort chooses pick and place points on a top-down RGB-D image. LIBERO uses continuous arm control, a different camera, and tasks such as opening drawers. So CLIPort cannot be used directly without changing its action space.

**3. VIOLA to LIBERO (priority 2)**

I plan to start this after the seed-42 decision below, using the same evaluation as the within-LIBERO runs. Two corrections to my earlier summary:
- The earlier pick-and-place result was 4/5 episodes lifting the bowl, but only 1/5 full successes. With longer training, the same single task reached 20/25.
- The earlier VIOLA-only model had 0/20 success on LIBERO, although its motion was more stable than the Bridge model's.

**Questions**

1. **How should I continue the core experiment?**
   - (a) Run seeds 43 and 44 for Spatial, Object and Goal as planned. Keep LIBERO-10 at seed 42 only and report it as a floor result. This saves about 70 GPU hours.
   - (b) First add a wrist camera to the model, then rerun all 48 runs. Spatial and LIBERO-10 might then be high enough to compare conditions, but this costs about one more week.
   I would suggest (a), because Object and Goal already leave room to compare the conditions.
2. **For the baselines,** is it acceptable to cite the BAKU RT-1 number and run my own RT-1-style baseline (a discretised action head) on the same suites and evaluation? For CLIPort, should I adapt it to LIBERO, or explain why it is not applicable?

Best regards,
Zixiao

---

## 中文对照（给你自己看）

**1. LIBERO 内四种增强条件（优先级 1）**

- 设置：
  - 4 个标准套件，每个套件单独训练，每个任务 50 条示教全用；
  - 4 条件 × 4 套件 × 3 种子 = 48 次；
  - 模型和以前一样：冻结 DINOv2 + 冻结 CLIP 文本 + Adapter + 扩散动作头；输入是远景相机 128×128、指令、关节状态；
  - 训练量先用 LIBERO-90 里不参加测试的 10 个任务试跑定下来（试跑成功率 41.6%）。
- 增强：
  - 每条指令 10 条换说法，训练用 5 条，测试用 5 条；
  - 反事实是"目标物体不在当前场景里"的别的 LIBERO 任务的指令，配"不动"，占训练样本的 20%；
  - 不能只从同一套件里选，因为 Spatial 和 Goal 的 10 个任务在同一个场景，同套件的别的指令其实做得到。
- 评测：每个任务原指令 50 次（官方初始状态）+ 5 条测试换说法共 25 次；各条件用同样的随机种子，回合一一配对。
- 进展：种子 42 的 16 个模型都训练完了，大部分已评测，结果见英文表格。
- 检查：
  - LIBERO-10 接近 0：找过程序错误，没找到。试跑时的旧评测程序也是 0/20；在训练示教上的动作误差和试跑模型（仿真 41.6%）差不多。LIBERO-10 任务很长（平均 276 步），每个要连做两件事；模型只看一个相机、不看历史，误差会累积。
  - Spatial 低（约 9%）：视频里机器人通常走到了指令说的那个碗，说明用了语言，但抓不起来。可能是 128×128 远景不够精确；已发表的结果一般还用腕部相机。
  - 在成功率较高的 Object 和 Goal 上，**反事实增强明显降低了成功率**：Object 不增强 43.4%、只做反事实 21.6%、全部组合 9.0%；Goal 不增强 18.0%、只做反事实 11.0%、全部组合 9.8%（原指令）。
    只换说法两边不一样：Object 下降（36.6%），Goal 上升（26.4%）。
    只有一个种子，原因还没查。一种可能是"不动"的反事实目标让模型在正常指令下也容易停住或犹豫。
  - Spatial 和 LIBERO-10 成功率太低，条件之间几个百分点的差别可能只是随机波动。

**2. RT-1、CLIPort 已发表的数字（优先级 3）**

- 查了老师第一封邮件里引用的两篇：RT-1（Brohan 等，RSS 2023）和 CLIPort（Shridhar 等，CoRL 2022），都没有 LIBERO 结果。RT-1 发布时还没有 LIBERO，CLIPort 用的是它自己的 Ravens 基准。
- LIBERO 原论文只有它自己的终身学习基线，没有 RT-1 和 CLIPort。
- RT-1 只找到 BAKU 论文里复现的 LIBERO-90 16%（用了腕部相机，90 个任务一起训练）；四个标准套件上没有。
- CLIPort 在 LIBERO 上没有结果。它是在俯视 RGB-D 图上选抓放点，LIBERO 是连续控制、相机不同、还有开抽屉之类的任务，不改动作方式就用不了。

**3. VIOLA → LIBERO（优先级 2）**

打算在下面的问题定下来之后开始，用和 LIBERO 内实验相同的评测。更正之前的两点：
- 抓放 4/5 是"把碗抓起来"，完整成功只有 1/5；训练更久以后，同一个任务到了 20/25；
- 之前只用 VIOLA 训练的模型在 LIBERO 上是 0/20，只是动作比 Bridge 模型稳。

**问题**

1. 核心实验怎么继续：
   - (a) 按计划补 Spatial、Object、Goal 的种子 43、44，LIBERO-10 只留种子 42，作为"在底部"的结果报告，省约 70 GPU 小时；
   - (b) 先给模型加腕部相机，再把 48 次全部重跑，多花约一周。
   我建议 (a)。
2. 基线：能否引用 BAKU 的 RT-1 数字，再自己在同样的套件和评测上跑一个 RT-1 式的基线（分箱动作头）？CLIPort 是改造后接到 LIBERO 上，还是在论文里说明它不适用？
