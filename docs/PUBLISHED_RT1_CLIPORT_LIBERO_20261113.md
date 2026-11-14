# 已发表的 RT-1 / CLIPort 在 LIBERO 上的结果（2026-11-13 查）

老师第八封邮件第 3 项：先找已发表的 RT-1、CLIPort 在 LIBERO 上的数字；没有的话才自己跑。

## 结果

| 方法 | 找到的 LIBERO 结果 | 来源 | 条件 |
|---|---|---|---|
| RT-1 | **LIBERO-90：16%**（多任务，一个模型做 90 个任务） | BAKU（Haldar 等，NeurIPS 2024）表 1 | 作者自己的复现（RT-1 动作头，把连续动作均匀分箱）；每个任务 50 条示教；每个任务评测 10 次；输入为第三人称相机 + 腕部相机 + 机器人状态 |
| RT-1 | Spatial / Object / Goal / LIBERO-10 四个标准套件：**没找到** | — | BAKU 的 LIBERO-10 表里只有 MT-ACT（68%）和 BAKU（86%），没有 RT-1 |
| CLIPort | **没找到**任何 LIBERO 结果 | — | CLIPort 原文用的是自己的 10 个桌面任务（Ravens），不是 LIBERO |

同一张表的参照：MT-ACT 在 LIBERO-90 上 54%，BAKU 90%。

## 为什么没有人报告 CLIPort 在 LIBERO 上的结果（推测）

CLIPort 的动作是"在俯视 RGB-D 图上选抓取点和放置点"，再由固定的抓取放置动作执行。LIBERO 是连续 7 维末端控制，相机也不是俯视，还有开抽屉、开炉灶等不是抓放的任务。所以 CLIPort 不能直接用在 LIBERO 上，需要改动作方式。

## 和我们的结果比时要注意

- BAKU 的 RT-1 用了腕部相机，我们只用 agentview 一个相机。
- BAKU 是 90 个任务一起训练，我们是每个套件 10 个任务单独训练，任务集合不同，不能直接比。
- 评测次数不同：BAKU 每个任务 10 次，我们 50 次。

## 需要决定

按老师的说法，四个标准套件上没有已发表的 RT-1 数字，CLIPort 完全没有，那就要考虑自己跑。是否跑、跑哪一个，需要你决定，可能要先问老师：

- RT-1：可以按 BAKU 的做法复现（分箱动作头），用和四条件实验相同的数据和评测。需要额外的训练和评测时间。
- CLIPort：要先设计怎么接到 LIBERO 的连续控制上，工作量明显更大，结果也很难说是"CLIPort"。

来源：
- BAKU 论文：https://arxiv.org/abs/2406.07539 （表 1、表 2，以及第 4 节对 RT-1 复现的说明）
- CLIPort 论文：https://arxiv.org/abs/2109.12098
- RT-1 论文：https://arxiv.org/abs/2212.06817

## 和老师第一封邮件里的引用核对（2026-11-14）

- RT-1：老师引用的是 Brohan 等，"RT-1: Robotics transformer for real-world control at scale"，RSS 2023，就是 arXiv 2212.06817 这篇。
  这篇 2022 年 12 月发布，LIBERO 是 2023 年才出的，所以 RT-1 原文里不可能有 LIBERO 的结果。LIBERO-90 上的 16% 是 BAKU 作者自己复现 RT-1 得到的。
- CLIPort：老师引用的是 Shridhar、Manuelli、Fox，"CLIPort: What and where pathways for robotic manipulation"，CoRL（PMLR vol. 164），就是 arXiv 2109.12098 这篇。
- 另外，第一封邮件里 CLIPort 本身也被列为**评测基准**之一（https://cliport.github.io ，研究问题写的是"在 LIBERO 和 CLIPort 基准上"）。所以 CLIPort 最自然的比较方式，可能是在 CLIPort 自己的基准上，而不是在 LIBERO 上。
