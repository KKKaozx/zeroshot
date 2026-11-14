# 待排除问题清单（2026-11-02 起）

原则：先把我们自己能用实验排除或确认的问题逐个做完，剩下需要老师决定的统一整理后再问。
每项做完后在这里更新状态和结果文件。

## A. 自己可以查的（按成本从低到高）

| # | 问题 | 怎么查 | 成本 | 状态 |
|---|---|---|---|---|
| 1 | LIBERO 的指令本身是不是 Bridge 没见过的说法？ | 冻结 CLIP 文本特征：每条 LIBERO 指令到最近 Bridge 训练指令的相似度，对比 Bridge 开发指令到训练指令 | 本机约 1 分钟 | **已做**：部分有差距。LIBERO 0% 指令与 Bridge 完全相同（Bridge 开发 36%）；最近邻余弦 0.74（开发去掉相同句后 0.87）；词汇覆盖 94%（开发 98.5%），19 个没见过的词主要是 LIBERO-Object 的商品名（ketchup、milk、bbq、pudding……）和 ramekin、caddy、moka、wine。LIBERO-Goal 的目标词基本都见过，但语言方向检查在 Goal 也失败，说明主要问题仍是画面对应。`deployment/open_questions_20261102/q1_instruction_gap.py` → `reports/open_questions_20261102/q1_instruction_gap.json` |
| 2 | 画面差距里，分辨率占多少？ | LIBERO 改用 256/512 渲染（Bridge 原图 256），重算 DINO 最近邻相似度和语言方向检查 | 本机约 10 分钟 | **已做：基本排除**。40 个场景到最近 Bridge 训练画面的 DINO 余弦 128/256/512 = 0.420/0.446/0.449（Bridge 开发→训练 0.845），只缩小约 7% 的差距；B3 语言方向在三种分辨率下都约为 0。128 渲染与试验观测逐像素一致。`deployment/open_questions_20261102/q2_render_resolution.py` → `reports/open_questions_20261102/q2_render_resolution.json` |
| 3 | 画面差距里，相机视角占多少？ | LIBERO 现有的其他相机视角分别算与 Bridge 的相似度 | 本机约 10 分钟 | **已做：基本排除**。6 个自带相机 + 4 个事先写定的"肩后"视角（256 渲染）：DINO 最近邻余弦 0.30–0.46，最好的 shoulder_left_high 0.464（agentview 0.446，Bridge 内部 0.845）。B3 语言方向：Object 全部约 0；Goal 有正有负（肩后右上 +1.1 cm、余弦 0.32，但左上 −0.5 cm、sideview −0.8 cm；标签置换 p 均 > 0.1），没有一致改善。注意：contrast 的 bootstrap 区间按"对"重抽，没考虑同一指令在各画面重复，偏窄。`deployment/open_questions_20261102/q3_camera_viewpoint.py` → `reports/open_questions_20261102/q3_camera_viewpoint.json`（含视角拼图） |
| 4 | 模型能不能完成需要抓取的任务？ | 按 236840 的方式做域内上限参照：选一个 LIBERO-Object "捡起放进篮子"任务训练，固定 5 回合 | 集群约 1 小时，需你提交 | **已做（作业 242271）：能抓，放置不稳**。任务 `libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate`（不在正式40），配方同 236840。训练 11 分钟；离线动作误差 0.0059（训练均值 0.046，保持上一步 0.036）——**更正 11-03：该包 train.py 沿用了 236840 写死的下标（1509–1887），所谓"开发"128 窗实际是训练 demo 的帧，不是留出误差；5 回合仿真结果不受影响，VIOLA 包已修正**。本机 5 个固定初始状态（demo 25–29）：**成功 1/5**（demo 26，108 tick）。看画面：5 回合中 4 回合把碗抓离了原位（25、26、28、29），1 回合没抓到（27）；失败的抓起回合都在盘子旁边举着碗不放，夹爪反复开合（25、29 各切换 25、29 次）。结论：模型结构在域内能学会抓取，主要弱点在"对准盘子并松开"这一步；5 回合不构成统计结论。`reports/libero_native_grasp_242271/`（`rollouts/report.json`，`review/` 拼图） |
| 5 | 多来源 OXE 模型（227223）在源端留出数据上行为如何？ | 离线行为指标，与 Bridge-only 模型同口径比较 | 本机，需先接线 | **已做（用 10-27 已有结果，无需新接线）：四源模型在源端就不行**。227223（四源无增强 epsilon，seed42，65536 步）在每个来源 8 个留出窗口上，与"不动"基线的位置误差比（<1 才算比不动好）：第一点 Bridge 3.70、Language Table 1.86、BC-Z 1.65、Fractal 2.08；整条路径 1.93 / 1.94 / 2.04 / 1.79；32 个窗口里只有 0–2 个比不动好。连训练窗口也是 1.80 / 0.97 / 1.52 / 1.61（路径 1.40–1.72）。对比 Bridge-only B3 开发集：第一点 0.58、路径 0.63。注意口径不完全相同（227223 用 reached-pose 标签、每源只有 8 窗；B3 用 future_pose 开发集），但差距方向和幅度都很大。结论：多源模型连源端都没学会，不能用它替代 Bridge-only 做零样本，也不能用它解释 LIBERO 失败。`reports/oxe_source_validation_decode_20261027/attempt1/report.json`、`reports/oxe_source_train_decode_20261027/attempt1/report.json`、`reports/patch_readout_v2_241155/extracted/summary.txt` |
| 6 | 各本地数据集的画面与 Bridge、与 LIBERO 分别有多像？（为"相似度 vs 泛化"实验挑数据集） | B3 的冻结 DINO CLS，每组查询 80 帧（40 条 episode 的首帧+中间帧），画面库统一 2000 帧，最近邻余弦 | 本机约 10 分钟 | **已做：能拉开档**。自己对自己（不同 episode）0.82–0.95。**到 Bridge**：Language Table 0.65、Fractal 0.53、Fanuc 0.46、BC-Z 0.43、LIBERO 0.41、VIOLA 0.38。**到 LIBERO**：VIOLA 0.71（同为仿真 Panda）、Fanuc 0.45、BC-Z 0.43、Fractal 0.32、Bridge 0.35、Language Table 0.26。同机器人对：BC-Z→Fractal 0.65。本地 VIOLA 是 robosuite 仿真数据（Panda，3 个任务各约 100 条，无语言字段），不是真机。注意：相似度不对称（LT→Bridge 0.65，但 Bridge→LT 0.30）；"用 A 训练、在 B 测"时看 B→A 这个方向。第一次运行 VIOLA 被错误上下翻转，旧结果保留在 `q6_superseded_viola_flipped/`。`deployment/open_questions_20261102/q6_dataset_similarity.py` → `reports/open_questions_20261102/q6_dataset_similarity.json`、`q6_dataset_examples.png` |
| 7 | 画面更像 LIBERO 的源数据，零样本是不是更好？（VIOLA 0.71 vs Bridge 0.35） | 计划 `docs/VIOLA_TO_LIBERO_PLAN_20261103.md`：只用 VIOLA（仿真 Panda）sort+stack 训练（作业 243465），和 B3 在同样 4 个 LIBERO-90 任务 × 5 初始状态上比 | 集群 24 分钟 + 本机约 50 分钟 | **已做：动作更"正常"，但没有更会完成任务**。VIOLA 模型在 VIOLA 留出 demo 上离线误差 0.039（均值基线 0.057、保持上一步 0.062），学到了但不算很好。LIBERO 20 回合对比（同任务同初始状态配对）：成功 0 vs 0；抬起点名物体 0 vs 0；离点名物体最近距离 21 vs 25 cm（初始 30 cm；VIOLA 靠近更多 14/20 对，符号检验 p=0.12，不显著）；末端净漂移 **29 vs 61 cm**（VIOLA 更小 19/20 对，p<0.001）；两者都从未进入 10 cm 以内。看录像：VIOLA 夹爪保持朝下、在桌面上方移动并往篮子/托盘方向去；B3 夹爪乱转、甩出画面。注意：VIOLA 模型的转动维度训练时恒为 0，它根本不会转腕，这本身就会减少乱动；机械臂/控制器也相同。所以只能说"更像的源数据让动作更受控"，不能说"让任务迁移成功"。统计脚本第一次把"物体相对夹爪的位置"当物体，已修正并用保存的记录重算（`b3/report_recomputed.json`，原报告保留）。`deployment/viola_to_libero_eval/`，`reports/viola_to_libero_243465/`（`compare_frames.png`） |

已经排除或确认的（证据见 `reports/PATCH_READOUT_V1_V2_SUMMARY_20261102.md`）：
- 本体输入（夹爪状态、绝对位置）会带偏，但去掉以后仍然漂（B3）。
- 速度输入不是漂移来源（闭环关掉速度后仍然漂）。
- 统一换一种坐标轴约定修不好语言方向（48 种置换扫描，`direction_check_v2.json`）。
- 模型在 Bridge 上确实使用语言（`language_check.json`）；在 LIBERO 上语言会改变路径，但方向和点名物体无关。
- 模型结构在 LIBERO 域内能完成不需要抓取的任务（236840 关抽屉 5/5）。

## B. 需要老师决定的（攒齐后统一问）

> 2026-11-03：A 项全部做完，已整理成邮件草稿 `docs/TEACHER_QUESTIONS_20261103.md`（以那份为准：加了"只用 Bridge 做源数据"一问，第 4 条改写库状态更新为 7B 受控生成 39/40）。

1. 5 条件 / 13 模型矩阵的主要评估，是否可以改为 Bridge/OXE 留出集上的语言鲁棒性评估，LIBERO 零样本作为有诊断的负结果来写？
2. 论文里能否加入"LIBERO 域内训练"作为上限参照（不进入零样本主结果）？
3. 训练步数：缓存方式下每个模型 10000 步，原计划是 65536 步。
4. 同义改写语言库：本地 Qwen2.5-1.5B 生成的 8 组全部不合格，能否换用更大的模型或其他生成方式？
