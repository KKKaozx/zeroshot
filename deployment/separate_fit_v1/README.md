# 五个真实数据集分别训练（separate_fit_v1）

2026-11-03。计划见 `docs/SEPARATE_FIT_CROSS_PLAN_20261103.md`。**代码和数据已准备；未提交训练。**

## 要回答的问题

1. Bridge、Fractal、BC-Z、Language Table、Fanuc 各自单独训练，在自己的留出数据上能不能学会？
2. 之后在本机做交叉测试（用 A 训练、在 B 上测），看泛化是否随画面相似度变好。交叉测试不在这个包里。

## 与 viola_native_v1 的区别

| 项 | viola_native_v1 | 本包 |
|---|---|---|
| 数据 | VIOLA 仿真，2 个任务 | 5 个真机数据集，每个一个作业 |
| 标签 | LIBERO 原生 20Hz 动作 | 未来 0.2…3.2 秒末端位移（米）+ 夹爪闭合=1 |
| 本体输入 | 9 维关节+手指 | 全为 0（各机器人不可比） |
| 指令 | 每个任务 1 句固定指令 | 数据集自带指令 |
| 帧数 | 17669 / 4428 | 每个数据集训练 16000、留出约 3000 |

不变：冻结 DINOv2 + CLIP 文本，8 层 Adapter，x0 扩散头；16 步 × 7 维；batch 16，Adam 1e-4，seed 42，8192 次更新，只用最后端点。

## 文件

- 代码（`separate_fit_v1_code_20261103.zip`）：`train.py`、`verify.py`、`cpu_checks.py`、`separate_fit_data.py`、`native_policy.py`、`frozen_encoders.py`、`vendor/`、`code/`、`protocol.json`、`text_config.json`、`job.sh`、`submit_once.sh`、`SHA256SUMS`。
- 数据（每个数据集一个 zip，`separate_fit_v1_<dataset>_20261103.zip`）：`data/<dataset>/` 里的 `inputs.npz`、`plan.npz`、`normalizer.json`、`inputs_receipt.json`、`SHA256SUMS`。

## 预算

单 A40，Slurm 上限 1 小时。预计每个 25–40 分钟（编码约 19000 张图约 6 分钟，8192 次更新约 20 分钟）。
显存约 22–30 GiB（fp32 特征库约 20 GB），内存 32G。

## 上传与提交（由你手动执行）

本机 PowerShell（代码 + 5 个数据 zip）：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\separate_fit_v1_*_20261103.zip" "zixiao005@10.97.216.128:/projects/Zeroshot/"
```

集群：

```bash
cd /projects/Zeroshot
test ! -e separate_fit_v1
for z in separate_fit_v1_*_20261103.zip; do unzip -n "$z"; done
cd separate_fit_v1
sha256sum -c SHA256SUMS
for d in bridge fractal bc_z language_table fanuc; do (cd data/$d && sha256sum -c SHA256SUMS); done
for d in bridge fractal bc_z language_table fanuc; do bash submit_once.sh $d; done
```

每个数据集只能提交一次（`job_id_<dataset>.txt` 记录作业号）。

看日志（以 bridge 为例）：

```bash
JOB=$(cat /projects/Zeroshot/separate_fit_v1/job_id_bridge.txt)
tail -n 40 -F /projects/Zeroshot/logs/separate-fit-bridge-${JOB}.out
```

完成标志是 `SEPARATE_FIT_COMPLETE`。

## 完成后

1. 看日志最后 `metrics.heldout`：`ratio_to_no_motion` 和 `ratio_to_train_mean` 都要 < 0.9，才算第 1 关通过。
2. 每个数据集下载 `runs/separate-fit-<dataset>-<JOB>/` 里的 `policy.pt`、`report.json`、`predictions.npz` 到 D 盘（`latest.pt` 不用下载）。
3. 本机做交叉测试（脚本另写）。
