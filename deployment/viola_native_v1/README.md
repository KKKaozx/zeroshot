# VIOLA 源端训练（之后零样本到 LIBERO）

2026-11-03。计划见 `docs/VIOLA_TO_LIBERO_PLAN_20261103.md`。**代码和数据已准备；未提交训练。**

## 要回答的问题

源数据画面和 LIBERO 越像，零样本迁移是不是越好？
VIOLA（robosuite 仿真 Panda）到 LIBERO 的 DINO 画面相似度是 0.71，Bridge 只有 0.35（清单第6项）。
这个包只在 VIOLA 上训练，不用任何 LIBERO 数据。训练完以后在本机放进 LIBERO-90 测试，和 B3 比较。

## 与 242271（LIBERO 抓碗）的区别

| 项 | 242271 | 本包 |
|---|---|---|
| 数据 | LIBERO 一个任务，demo 0–19 训练、20–24 开发 | VIOLA sort + stack，各 demo 0–79 训练、80–99 开发 |
| 指令 | 1 句 | 每个任务 1 句固定指令（VIOLA 没有语言） |
| 动作 | LIBERO 原生 7 维 | VIOLA 4 维 [dx,dy,dz,夹爪] 写成 [dx,dy,dz,0,0,0,夹爪] |
| 样本 | 每帧 | 隔一帧取样（目标仍用完整逐步动作） |
| 帧数 | 2760 / 616 | 17669 / 4428 |
| 更新次数 | 4096 | 8192（数据约 6.5 倍，训练前定好） |
| 开发指标下标 | 写死，实际取到训练帧（旧包缺陷） | 按 split 取，已修正 |

不变的部分：
- 模型：冻结 DINOv2 + CLIP 文本，8 层 Adapter，扩散动作头。
- 每次预测 16 步、执行 4 步，batch 16，Adam 1e-4，seed 42，只用最后端点。
- 9 维关节+手指状态。

已核对：
- VIOLA 控制器 OSC_POSITION，位置上限 0.05 m、kp150、20Hz、相机 128，和 LIBERO 的位置部分相同；夹爪正值为闭合。
- VIOLA 图像本身是正向的。准备时先翻成 OpenGL 方向，训练代码再翻一次就是正向（见 `reports/viola_native_preparation_20261103/orientation_check_first_sample.png`）。
- 观测与动作的先后关系和 LIBERO 示教一致。

## 预算

单 A40，Slurm 上限 1 小时。预计 25–40 分钟（编码约 6 分钟，8192 次更新约 20 分钟）。
显存约 25–32 GiB（fp32 特征库约 23 GB），内存 32G。

## 上传与唯一提交（由你手动执行）

本机 PowerShell：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\viola_native_v1_20261103.zip" "zixiao005@10.97.216.128:/projects/Zeroshot/"
```

集群：

```bash
cd /projects/Zeroshot
test ! -e viola_native_v1
unzip -n viola_native_v1_20261103.zip
cd viola_native_v1
sha256sum -c SHA256SUMS
bash submit_once.sh
```

看日志：

```bash
JOB=$(cat /projects/Zeroshot/viola_native_v1/job_id.txt)
tail -n 60 -F /projects/Zeroshot/logs/viola-native-${JOB}.out
```

完成标志是 `VIOLA_NATIVE_COMPLETE`。

## 完成后

1. 先看日志里 development 的离线误差：必须比"训练均值""保持上一步"两个基线都小，说明在 VIOLA 内部学会了。
2. 下载 `runs/viola-native-<JOB>/policy.pt` 和小报告到 D 盘（`latest.pt` 不用下载）。
3. 本机在 4 个 LIBERO-90 任务上和 B3 一起测试（评估脚本另写，不在本包里）。
