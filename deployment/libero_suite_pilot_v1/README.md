# 10 任务试跑：多少次训练才够（2026-11-10）

四条件计划（`docs/LIBERO_FOUR_CONDITIONS_PLAN_20261108.md`）第 5 节第 2 步。**这不是正式结果，只用来定训练量。**

## 做什么

- **任务**：LIBERO-90 中固定随机抽取的 10 个任务（`numpy default_rng(0)`），列在 `tasks.json`，都不在最终 40 个测试任务里。
  每个任务 50 条示教全部用于训练，共 74,394 帧，和 LIBERO-Object（74,507 帧）一样大。
- **模型和训练**：和单任务检查里 20/25 的配方完全相同（`docs/LIBERO_LONGER_TRAINING_CHECK_20261108.md`），只是把 1 个任务换成 10 个：
  - 冻结 DINOv2 + 冻结 CLIP 文本 + 8 层 Adapter + 扩散动作头；
  - 一次预测 16 步、执行 4 步；
  - batch 16，学习率 1e-4，seed 42，不加增强。
- **训练量**：120,000 次更新，在 3 万、6 万、9 万、12 万次各存一份 `policy_<n>.pt`。
- **速度**：画面在作业开始时只编码一次，fp16 存在 A40 显卡上（约 36.5 GiB）。
  - 编码估计 20–30 分钟，训练估计每次更新约 0.14 秒，合计约 5–6 小时。
  - Slurm 上限 11 小时；10.5 小时没跑完会自动保存 `latest.pt` 并停止，可以续训。
- **评测**：在本机用 `evaluate_suite.py`，用官方 LIBERO-90 初始状态，每个任务 50 个回合，多个回合同时跑。

## 选定规则（事先写定）

取成功率与最好一份相差不超过 5 个百分点的**最少**更新次数，作为正式训练量。
如果 12 万次时还在明显上升，就再续训一次。以仿真成功率为准，不看离线误差。

## 上传和提交（由你手动执行）

本机 PowerShell（压缩包约 1.6 GB）：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\libero_suite_pilot_v1_20261110.zip" "zixiao005@10.97.216.128:/projects/Zeroshot/"
```

集群：

```bash
cd /projects/Zeroshot
test ! -e libero_suite_pilot_v1
unzip -n libero_suite_pilot_v1_20261110.zip
cd libero_suite_pilot_v1
bash submit_once.sh
```

`submit_once.sh` 会先核对文件、在登录节点做一次 CPU 检查，并确认项目空间还剩 10 GB 以上，然后只提交一次。

看进度：

```bash
JOB=$(cat /projects/Zeroshot/libero_suite_pilot_v1/job_id.txt)
tail -n 20 /projects/Zeroshot/logs/libero-suite-pilot-${JOB}.out
```

日志会显示 `ENCODING`（编码进度）、`UPDATE`（每 1000 次一行，含每次更新用时）和 `SAVED policy_<n>.pt`。
如果开头就报"显存放不下全部画面特征"，说明这台 A40 的显存不够，请把日志发给我。

如果超时停在中途（日志最后是 `STOPPED at update ...`），续训：

```bash
cd /projects/Zeroshot/libero_suite_pilot_v1
sbatch job.sh <原来的JOB号>
```

## 完成后

1. 下载 `runs/libero-suite-pilot-<JOB>/` 里的 `policy_30000.pt`、`policy_60000.pt`、`policy_90000.pt`、`policy_120000.pt`（每个约 0.5 GB）、`report.json` 和 `updates.jsonl` 到 D 盘。
2. 本机评测每一份（每份约 1.5–2 小时）：

```powershell
D:\ntu_related\dissertation\Zero_shot\training_cache\libero_native_env_v1\Scripts\python.exe deployment\libero_suite_pilot_v1\evaluate_suite.py --checkpoint <policy文件> --output reports\libero_suite_pilot_<JOB>\eval_<n>
```

## 限制

- 这是目标域监督，不是零样本。
- 10 个任务来自不同场景，比正式套件更杂；正式套件需要的训练量可能略有不同。
- 只有 1 个种子。
