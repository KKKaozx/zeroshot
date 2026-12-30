# 指令换一种说法，机器人为什么会做错？

[English](README.md)

机器人能完成"把碗放到盘子上"，同一个要求换一种说法，它却可能失败。
这个项目研究**失败的时候机器人实际做了什么**，以及怎样通过训练和指令处理减少失败。
这是南洋理工大学的硕士论文项目（进行中），所有机器人实验都在 LIBERO 仿真平台（MuJoCo）上完成。

![从左到右，换过的说法和原指令越来越不像，机器人越来越常把碗放到柜子上](docs/figures/default_task_by_similarity.png)

*VLA-Adapter 在 LIBERO-Para 上的结果。从左到右，说法和原指令越来越不像，机器人越来越常去做同一个别的任务：把碗放到柜子顶上（黑色部分）。*

## 目前的主要结果

| 问题 | 结果 | 详细 |
|---|---|---|
| 换说法失败时，机器人在做什么？（VLA-Adapter，19,490 个回合） | 失败的说法里，35% 使机器人做成了别的任务。其中 75% 是同一个"默认任务"，而且多数不是最相似的那个任务。 | [结果](docs/COMPETING_TASK_RESULTS_20261222_en.md) |
| 一个词组能不能把机器人带偏？（自训策略，20 个模型，50,700 个回合） | 把 "onto" 换成 "on top of"，误把碗放到柜子上的比例从 1.0% 升到 36.2%（没有做数据增强的十个模型，方向全部一致）。另外三个词组没有发现影响。 | [结果](docs/PHRASE_TEST_RESULTS_OWN_20261227_en.md) |
| 词组不在命令里，还有影响吗？（18,000 个回合） | 有，但弱一些。同样十个模型：对照 1.1%，词组在描述别人动作的从句里 18.7%，在命令里 36.0%。 | [结果](docs/RESULTS_CLAUSE_AND_MINIVLA_20261229_en.md) |
| 另一个开源模型也有默认任务吗？（MiniVLA，LIBERO-90） | 平均来看有：做错时，默认任务占 58.9%，同场景的其他任务平均占 15.9%（校正后 p = 0.036，四个场景）。四个场景里有两个的默认任务排第一。 | [结果](docs/MINIVLA_RESULTS_C_CHECK_20261230_zh.md) |
| 训练时加入改写的指令有用吗？（自训策略，三个种子） | LIBERO-Goal 从 31.8% 升到 41.2%，每个种子都升高。LIBERO-Object 从 43.4% 降到 33.1%，每个种子都降低。 | [结果](docs/LIBERO_FOUR_CONDITIONS_SEEDS_20261119.md) |
| 先用大模型翻译指令行不行？（Qwen2.5-7B 加 MiniVLA） | 对训练过的任务，成功率从 62.4% 升到 82.7%。遇到新要求时，如果强制选一个任务，75.0% 的回合会做错，所以必须允许它回答"都不是"。 | [结果](docs/MINIVLA_RESULTS_C_CHECK_20261230_zh.md) |

**不成立的结果也如实记录：** 动手前把几个预警信号组合起来，并不比简单的文字相似度好（p = 0.32）；"留下哪个名词决定会不会去做默认任务"这条规律，在 MiniVLA 上校正后不成立。

## 策略结构

![策略结构](docs/figures/policy_architecture.png)

用冻结的 DINOv2 提取图像特征、CLIP 提取文字特征，经交叉注意力融合，再由扩散 U-Net 预测未来 16 步动作。
开源模型 VLA-Adapter 和 MiniVLA 只做评测，没有再训练。

## 内容在哪里

| 内容 | 位置 |
|---|---|
| 当前研究的策略、训练和评测 | [`deployment/libero_training_study_v1`](deployment/libero_training_study_v1)、[`deployment/libero_training_study_eval_v1`](deployment/libero_training_study_eval_v1) |
| 四种数据增强的对照 | [`deployment/libero_four_conditions_v1`](deployment/libero_four_conditions_v1)、[`deployment/libero_four_conditions_eval_v1`](deployment/libero_four_conditions_eval_v1) |
| 词组检验和从句检验 | [`deployment/libero_phrase_test_v2`](deployment/libero_phrase_test_v2)、[`deployment/libero_clause_test_v1`](deployment/libero_clause_test_v1) |
| VLA-Adapter 和 MiniVLA 的评测 | [`deployment/vla_adapter_para_v1`](deployment/vla_adapter_para_v1)、[`deployment/minivla_test_v1`](deployment/minivla_test_v1) |
| 动手前检查和指令翻译 | [`tools/check_before_acting_20261227`](tools/check_before_acting_20261227) |
| 分析程序 | [`tools`](tools) |
| 每个回合的结果 | [`reports`](reports) |

`deployment/` 里每个包都有自己的说明，多数还有校验清单。模型权重、数据集、视频和超过 1 MB 的文件没有放进来，所以这里是代码和结果的记录，不能一条命令直接运行。

## 先写方案，再看结果

主要检验的假设、分析方法和预测，都在运行之前写好：
[词组检验](docs/PHRASE_TEST_PROTOCOL_20261225_en.md) ·
[从句检验](docs/CLAUSE_TEST_PROTOCOL_20261227_en.md) ·
[MiniVLA](docs/SECOND_SETTING_PROTOCOL_V3_20261227_en.md) ·
[训练研究](docs/TRAINING_STUDY_PROTOCOL_20261225_en.md)和[修订](docs/TRAINING_STUDY_REVISION_20261227_en.md) ·
[物体检验](docs/OBJECT_TEST_PROTOCOL_20261229_zh.md)

## 进度（2026 年 12 月 30 日）

- **已完成：** 上面表格里的结果。
- **正在运行：** 训练研究的评测（训练指令的写法和示范数量，会不会造成默认任务），以及 MiniVLA 的物体检验。
- **局限：** 只有仿真；自训策略的成功率不高，不同种子差别很大；有几个结果只在一个场景里测过。

更早的工作（2026 年 9 月到 11 月的 Bridge、Push-T 和 VIOLA 实验）保留在 `reports/`、`docs/` 和 `cluster_packages/` 里。
原来的首页和进度记录在 [docs/archive/README_HISTORY_20261227.md](docs/archive/README_HISTORY_20261227.md)。
