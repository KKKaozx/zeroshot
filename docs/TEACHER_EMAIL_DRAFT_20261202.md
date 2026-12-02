# 给 Lipo 老师的邮件草稿（2026-12-02）

用法：英文部分可以直接放进邮件；最后的中文是给你自己看的对照，不用发。
详细证据：`docs/LIBERO_FOUR_CONDITIONS_SEEDS_20261119.md`、`docs/BASELINE_COMPARISON_LIBERO_PAPER_20261121.md`、`docs/VLA_ADAPTER_EVAL_20261117.md`。

---

## 英文草稿

Subject: Three-seed results on LIBERO, baseline table, and two questions

Dear Lipo,

Thank you for your reply. Over the past two weeks I was preparing for my final exams, so the project was not my main focus and progress has been slower than usual.

I followed option (a): seeds 43 and 44 are now trained and evaluated for Spatial, Object and Goal. LIBERO-10 stays at seed 42 as a floor result, and I did not add a wrist camera.

**1. Four conditions, three seeds**

Success rate in %, mean ± standard deviation over seeds 42, 43 and 44. Each cell is original instruction / held-out paraphrases.

| Suite | None | Paraphrase | Counterfactual | Combined |
|---|---|---|---|---|
| Object | 43.4±6.6 / 40.1±6.0 | 33.1±5.2 / 32.8±5.2 | 33.8±11.0 / 21.1±5.9 | 12.3±10.4 / 14.8±8.0 |
| Goal | 31.8±12.2 / 25.5±11.8 | 41.2±15.9 / 38.1±14.8 | 31.0±20.0 / 24.0±12.3 | 25.1±13.8 / 21.5±14.8 |
| Spatial | 10.7±4.8 / 7.6±3.7 | 9.8±2.8 / 9.7±2.8 | 11.1±10.8 / 6.7±5.1 | 11.0±4.7 / 11.6±8.0 |
| LIBERO-10 (seed 42 only) | 0.2 / 0.4 | 0.2 / 0.4 | 0.8 / 2.0 | 0.2 / 0.8 |

The seed-to-seed spread is large, so I compared each condition with "none" inside the same seed:

- **Paraphrase augmentation helped on Goal in all three seeds.** The gains were +8.4, +16.8 and +3.0 points on the original instruction, and +10.8, +16.8 and +10.4 on held-out paraphrases. On Object it was lower on the original instruction in all three seeds (−6.8, −1.2, −22.8).
- **The combined condition was below "none" in all three seeds** on both Object and Goal.
- **The counterfactual pattern did not fully hold across seeds**, which you asked me to check:

| Counterfactual minus none | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Object, original | −21.8 | +6.2 | −13.2 |
| Object, paraphrases | −28.8 | −6.8 | −21.6 |
| Goal, original | −7.0 | −10.2 | +14.8 |
| Goal, paraphrases | −2.8 | −9.6 | +8.0 |

  Only the drop on Object paraphrases appears in every seed. So my seed-42 statement that counterfactual augmentation clearly lowers success was too strong. I have not tested the "do not move" explanation directly. I will report the effect as unstable across seeds, and discuss your repulsive-action idea as an alternative.
- **On Spatial,** the differences between conditions are small compared with the seed spread.

With only three seeds these are trends, not statistically significant effects.

**2. Baselines from the LIBERO paper**

The closest baseline is the paper's multitask learning baseline (MTL), which trains one policy on all tasks of a suite together, as we do:

| Method (%) | Spatial | Object | Goal | LIBERO-10 |
|---|---|---|---|---|
| LIBERO MTL, ResNet-RNN | 61 | 10 | 59 | 20 |
| LIBERO MTL, ResNet-T | 83 | 54 | 80 | 48 |
| LIBERO MTL, ViT-T | 79 | 78 | 82 | 46 |
| Ours, no augmentation | 10.7 | 43.4 | 31.8 | 0.2 (seed 42) |
| Ours, paraphrase | 9.8 | 33.1 | 41.2 | 0.2 (seed 42) |

On Object, our result (43.4%) is above ResNet-RNN and below ResNet-T and ViT-T. On the other three suites we are below all three baselines.

Points to note:
- The setups differ. According to the paper and its official code, their policies use two cameras (including a wrist camera) and a 10-frame history, and select the best checkpoint. Ours uses one camera, no history and the final checkpoint.
- The MTL numbers are printed in the AUC column, and the paper does not say exactly how they are computed. I therefore cannot confirm that they are the same metric as our final success rate.
- SeqL, ER, EWC and PackNet are trained on one task after another and reported as FWT, NBT and AUC, so I would list them separately.
- I could not find a method called MTBC in the LIBERO paper or the LOTUS paper. Did you mean MTL?
- LOTUS is a separate paper (Wan et al., ICRA 2024). It uses a continual-learning split of Object, Goal and LIBERO-50, so it is not directly comparable.
- The LIBERO paper was published at NeurIPS 2023 (Datasets and Benchmarks track), so I will cite it that way.

**3. An additional check with a recent open-source model**

I also evaluated the official VLA-Adapter checkpoints (arXiv 2509.09372) with the same test instructions and initial states. I did no training. This model uses two cameras and a pretrained vision-language backbone.

| Suite | Original instruction | Held-out paraphrases | Paper |
|---|---|---|---|
| Spatial | 99.4% | 98.4% | 99.6% |
| Object | 98.6% | 99.2% | 99.6% |
| Goal | 96.6% | **74.4%** | 98.2% |
| LIBERO-10 | 94.2% | 91.6% | 96.4% |

- The original-instruction results are close to the paper, which suggests that my evaluation setup for this model is sound.
- Paraphrasing clearly hurts only on Goal. On the same initial states, the original wording reaches 96.4% and the paraphrases 74.4%.
- All ten Goal tasks start from the same scene, so only the instruction tells the robot what to do. This may explain why Goal is the sensitive suite, and it is also the suite where paraphrase augmentation helped our own model.
- In some failure videos the robot appears to carry out a different training task. For example, it takes the wine bottle to the rack instead of the top of the cabinet. I inspected only a few videos, so this is an observation, not a tested explanation.

**4. Next step: VIOLA to LIBERO**

As you asked, I will now move to the VIOLA-to-LIBERO experiment and report arm drift and success rate together.

**Questions**

1. Is it acceptable to use LIBERO MTL as the main published baseline, with the setup differences stated clearly?
2. Would you like me to add one small experiment: fine-tune VLA-Adapter on Goal with and without paraphrase augmentation, to test whether the augmentation recovers the 22-point drop? It would be a separate experiment and would not change the four-condition results. I have not yet estimated the GPU time. If you prefer, I will keep VLA-Adapter only as a reference evaluation.

Best regards,
Zixiao

---

## 中文对照（给你自己看）

**开头：** 前两周在准备期末考试，工作重心没有放在项目上，所以进展比较慢。按方案 (a) 做完了。Spatial、Object、Goal 的种子 43、44 都训练并评测完；LIBERO-10 只留种子 42；没有加腕部相机。

**1. 四条件，三个种子**

- 表格是三个种子的平均 ± 标准差，每格是“原指令 / 测试用换说法”。
- 种子之间波动大，所以在同一个种子里和“不增强”比：
  - 换说法增强在 Goal 上三个种子都更高（原指令 +8.4、+16.8、+3.0；换说法 +10.8、+16.8、+10.4）。在 Object 的原指令上三个种子都更低。
  - 组合在 Object 和 Goal 上三个种子都低于不增强。
  - 老师让检查的反事实规律没有完全重复：只有 Object 的换说法测试三个种子都下降；Object 原指令在种子 43 反而高 6.2，Goal 在种子 44 反而高 14.8 / 8.0。所以上封邮件说“反事实明显降低成功率”说重了。“不动”的解释没有直接验证过。论文里会写成“不同种子之间不稳定”，并讨论老师提的“远离物体”的做法。
  - Spatial 上各条件的差别比种子波动小。
- 只有三个种子，这些是趋势，不是统计显著的结论。

**2. LIBERO 论文的基线**

- 最接近的是 MTL（一个套件的任务一起训练）。Object 上我们 43.4%，高于 ResNet-RNN，低于 ResNet-T 和 ViT-T；另外三个套件低于全部三个基线。
- 要说明的：
  - 他们用两个相机、10 帧历史、挑最好的检查点；我们一个相机、没有历史、用最后的检查点。
  - MTL 的数字印在 AUC 那一列，论文没写清怎么算的，所以不能确认和我们的最终成功率是同一个指标。
  - SeqL、ER、EWC、PackNet 是一个接一个学任务，指标不同，单独列。
  - 两篇论文里都没找到 MTBC，问老师是不是指 MTL。
  - LOTUS 是另一篇论文（ICRA 2024），设定不同，不能直接比。
  - LIBERO 论文发表在 NeurIPS 2023。

**3. 额外检查：VLA-Adapter**

- 用官方模型、同样的测试指令和初始状态评测，没有训练。原指令结果和论文接近。
- 只有 Goal 换说法明显掉分（同样初始状态下 96.4% → 74.4%）。
- Goal 的 10 个任务初始场景相同，只能靠指令区分；这可能是原因。我们自己的模型也是在 Goal 上换说法增强有帮助。
- 有些失败视频里，机器人像是在做另一个训练任务（把酒瓶拿到酒架）。只看了少数视频，是观察，不是验证过的解释。

**4. 下一步：** 开始 VIOLA → LIBERO，手臂漂移和成功率一起报告。

**问题**

1. 能不能用 LIBERO 的 MTL 作为主要的已发表基线，并写清设置差别？
2. 要不要加一个小实验：在 Goal 上微调 VLA-Adapter，加和不加换说法增强各一次，看能不能补回掉的 22 分？不影响四条件结果；GPU 时间还没估。不做的话，VLA-Adapter 只当参照。
