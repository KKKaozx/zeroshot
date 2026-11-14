# 对照实验计划：VIOLA→LIBERO vs Bridge→LIBERO（2026-11-03，草案，待确认）

## 要回答的问题

源数据画面和 LIBERO 越像，零样本迁移是不是越好？

| 训练数据 | 画面到 LIBERO 的相似度（清单第6项） | 机械臂 |
|---|---|---|
| VIOLA（robosuite 仿真） | 0.71 | Panda，与 LIBERO 相同 |
| Bridge（真机） | 0.35 | WidowX |

预先写定的判断：如果在同一批 LIBERO 场景里，VIOLA 模型明显更会"接近并抓起物体"，而 B3 只是乱飘，就支持"相似度决定泛化"。
已知混杂：VIOLA 和 LIBERO 的机械臂、控制器也相同，所以结果不能完全归功于画面。这一点要写进结论。

## 已核对的事实

- VIOLA 控制器：OSC_POSITION、位置步长上限 0.05 m、kp 150、20Hz、agentview 128×128。LIBERO 是 OSC_POSE，位置部分完全相同。
  因此 VIOLA 的 4 维动作 [dx,dy,dz,夹爪] 可以直接写成 LIBERO 的 7 维 [dx,dy,dz,0,0,0,夹爪]（转动为 0，保持姿态）。
- VIOLA 本地有 3 个任务，各 100 条示教：
  - sort：把黄油和奶油奶酪放进箱子（烧烤酱是干扰物），平均 180 步；
  - stack：把黄油和奶油奶酪移到目标区，平均 262 步；
  - kitchen：灶台/锅，平均 587 步。
- VIOLA 没有语言字段。

## 做法

**训练（集群，由你提交，预计 30–40 分钟）**
- 配方：沿用 242271 的域内配方，代码几乎不改。原生 20Hz、一次预测 16 步执行 4 步、9 维关节+手指状态、4096 次更新。
- 数据：只用 sort 和 stack（和 LIBERO 的"捡起放进篮子"最接近）。kitchen 太长，先不用。
  - demo 0–79 训练，demo 80–99 开发；
  - 约 4.4 万帧。
- 指令：sort 用 "put the butter and the cream cheese in the bin"，stack 用 "move the butter and the cream cheese to the target region"。
- 先看开发集离线误差，必须比"训练均值""保持上一步"两个基线好，说明在 VIOLA 内部学会了。

**测试（本机）**
- 4 个 LIBERO-90 任务（不在正式 40 个里），物体和 VIOLA 一样：
  - LIVING_ROOM_SCENE1 pick up the cream cheese box and put it in the basket
  - LIVING_ROOM_SCENE2 pick up the butter and put it in the basket
  - LIVING_ROOM_SCENE3 pick up the cream cheese and put it in the tray
  - LIVING_ROOM_SCENE3 pick up the butter and put it in the tray
- 每个任务 5 个固定初始状态，每回合 400 tick。VIOLA 模型和 B3 跑同样的 20 个回合。
- 指标（事先写定）：
  1. 任务成功（LIBERO 自带判定）
  2. 点名物体是否被抬高 ≥ 5 cm
  3. 任何物体是否被抬高 ≥ 5 cm
  4. 夹爪离点名物体的最近距离
  5. 末端净漂移

## 不做的事

- 不用 LIBERO 数据训练，不按 LIBERO 结果挑模型或调参数。
- 不进入老师的 5 条件矩阵。
- 不删除旧结果。
