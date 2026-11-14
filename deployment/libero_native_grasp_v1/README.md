# LIBERO 单任务域内上限参照：需要抓取（把黑碗放到盘子上）

2026-11-02，待排除清单第4项（`docs/OPEN_QUESTIONS_20261102.md`）。**代码和数据已准备；未提交训练、未仿真。**
这是目标域监督的上限参照，不是 OXE→LIBERO 零样本结果，不进入老师 5 条件/13 模型矩阵。

## 要回答的问题

同一套模型结构（冻结 DINOv2 ViT-L/14 + 冻结 CLIP 文本 + 8 层 Adapter + 扩散动作头）在 LIBERO 域内训练时，
能不能完成**需要抓取**的任务？作业 236840 的关抽屉 5/5 成功，但夹爪全程张开，没有验证抓取。

## 与 236840 的唯一区别

| 项 | 236840（关抽屉） | 本包 |
|---|---|---|
| 任务 | `libero_90/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet` | `libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate` |
| 指令 | close the top drawer of the cabinet | put the black bowl on the plate |
| 夹爪 | 全程张开 | 先闭合再张开（30 条示教中 29 条切换 2 次，1 条 4 次） |
| 训练/开发帧 | 1509 / 379 | 2760 / 616 |
| 每回合预算 | 200 tick / 50 次调用 / 共 600 秒 | 400 tick / 100 次调用 / 共 1200 秒（示教平均 134 tick，最长 209） |

不变的部分：
- 演示划分：demo 0–19 训练，20–24 开发，25–29 只作最终 5 个初始状态。
- 训练设置：4096 次更新，batch 16，Adam，学习率 1e-4，seed 42，只用最后一个端点。
- 输入与动作：原生 20Hz 7 维动作，一次预测 16 步、执行 4 步后重新观察；输入为 9 维关节+手指状态和 agentview 128 画面。

该任务已核对不在正式 40 任务名单中。准备脚本：`tools/prepare_libero_native_grasp_20261102.py`；
收据另存 `reports/libero_native_grasp_preparation_20261102/receipt.json`。

## 预算

单 A40，Slurm 硬上限 1 小时（与 236840 相同）。236840 主体用时约 11 分钟；本包编码图像多约 1.8 倍，训练步数不变，
预计 15–30 分钟。显存约 7–12 GiB（fp32 特征库约 3.6 GB）。

## 上传与唯一提交（由你手动执行）

本机 PowerShell：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\libero_native_grasp_v1_20261102.zip" "zixiao005@10.97.216.128:/projects/Zeroshot/"
```

集群：

```bash
cd /projects/Zeroshot
test ! -e libero_native_grasp_v1
unzip -n libero_native_grasp_v1_20261102.zip
cd libero_native_grasp_v1
sha256sum -c SHA256SUMS
bash submit_once.sh
```

看日志（编号在 job_id.txt）：

```bash
JOB=$(cat /projects/Zeroshot/libero_native_grasp_v1/job_id.txt)
tail -n 60 -F /projects/Zeroshot/logs/libero-native-grasp-${JOB}.out
```

## 完成后

下载 `runs/libero-native-grasp-<JOB>/` 里的报告和 `policy.pt`（约 525MB）到 D 盘，然后在本机运行 5 个固定初始状态：

```powershell
D:\ntu_related\dissertation\Zero_shot\training_cache\libero_native_env_v1\Scripts\python.exe deployment\libero_native_grasp_v1\evaluate_local.py --root D:\ntu_related\dissertation\Zero_shot --checkpoint <policy.pt路径> --output D:\ntu_related\dissertation\Zero_shot\reports\libero_native_grasp_<JOB>\rollouts --run
```

判读：成功回合数只记录，5 个回合不构成统计结论；另外看 GIF 里是否真的抓起了碗。
