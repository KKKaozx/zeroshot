# 四种语言增强条件：正式评测（2026-11-12）

评测训练包 `libero_four_conditions_v1` 训练出的 48 个模型。计划见 `docs/LIBERO_FOUR_CONDITIONS_PLAN_20261108.md`（决定 4）。这是 LIBERO 目标域监督训练，**不是零样本**。

## 每个模型评测什么

每个任务 75 个回合，每个模型 10 个任务，共 750 个回合：

| 回合 | 指令 | 初始状态 |
|---|---|---|
| 50 | 原指令 | 官方 50 个初始状态 0–49 |
| 5 × 5 | 5 条测试换说法（训练中没出现过），每条 5 个回合 | 第 k 条用状态 5k–5k+4，合起来是状态 0–24 |

- 开始前先执行 10 步"不动、夹爪张开"让物体落稳；然后最多按官方步数执行：Spatial 220、Object 280、Goal 300、LIBERO-10 520。每步检查官方 BDDL 目标。
- 每次采样执行 4 步再重新观察，不做平滑（2026-11-11 检查过）。
- **配对**：每个回合的随机数（环境种子和扩散采样噪声）只由"套件、任务、初始状态"决定。所以 4 种条件、3 个种子、原指令和换说法之间，在同一初始状态上用的是完全相同的随机数。
  并行个数不同时，显卡计算的舍入误差会让结果有极小差别（本机检查：末端移动距离相差约 0.5%），所以正式评测固定用同一个并行数。
- 指标：
  - 原指令成功率（每个模型 500 个回合）；
  - 测试换说法成功率（250 个回合）；
  - 换说法差距 = 换说法成功率 − 同样 25 个初始状态上的原指令成功率。

## 文件

| 文件 | 内容 |
|---|---|
| `evaluate_four_conditions.py` | 评测程序（本机和集群都能跑） |
| `eval_texts.json` | 40 个任务的原指令 + 5 条测试换说法，以及 CLIP token |
| `eval_chunks.json` | 评测分组，和训练 `chunks.json` 一一对应 |
| `job_eval.sh` / `submit_eval_next.sh` | 集群作业和提交脚本 |
| `summarize_four_conditions.py` | 汇总成"条件 × 套件"表 |
| `protocol.json` | 评测设置 |
| 其余 `.py` 和 `vendor/`、`code/` | 从训练包原样复制的模型代码 |

## 本机小测（2026-11-12 已做）

用训练包小测时只训练了 60 次的 Goal 模型（不会成功，所以每个回合都跑满步数，是最慢的情况）：
- 流程跑通：原指令文字编码和训练时一致；BDDL 和初始状态文件和训练时一致；结果文件、汇总、续跑都正常。
- 一个完整任务（75 个回合 × 300 步，10 个环境并行）：1036 秒，每个环境步 0.046 秒（RTX 4060）。
- 并行 1 / 4 / 7 个环境的结果只差显卡舍入误差。
- 结果在 `reports/libero_four_conditions_eval_smoke_20261112/`。

**用时估算（最慢情况，所有回合都跑满）**：
- 本机：一个 Goal 模型约 2.9 小时，一个 LIBERO-10 模型约 5 小时；48 个模型约 150 小时。
- 集群 A40 还没实测。显卡更快，而且并行 20 个环境，预计每步 0.02–0.03 秒，48 个模型约 70–100 GPU 小时。
- 实际会成功的回合提前结束，所以会比上面少。

## 集群：上传和提交（由你手动执行）

本机 PowerShell：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\libero_four_conditions_eval_v1_20261112.zip" "zixiao005@10.97.216.128:/projects/Zeroshot/"
```

集群：

```bash
cd /projects/Zeroshot
unzip -n libero_four_conditions_eval_v1_20261112.zip
cd libero_four_conditions_eval_v1
bash submit_eval_next.sh
```

- 第一次运行会先做一次 CPU 检查（文件、冻结编码器），显示 `CHECK OK`。
- 它只提交"训练已经全部完成"的组。训练和评测共用每人 5 个作业的上限，**请先运行训练的 `submit_next.sh`，再运行这个**。
- 每天运行一次，直到显示 `ALL 21 EVAL CHUNKS (48 RUNS) COMPLETE`。
- 仿真用已有的 `envs/libero-eval-v1`（2026-10-26 作业 228153 在 A40 上跑通过 EGL）和 `libero_runtime_v1`。
- 输出：`runs/libero-4cond-v1-eval/<运行名>/`（每个任务一个 `task_<id>.json`，加 `summary.json` 和少量 GIF）。
- 日志：`logs/libero-4cond-eval-c<K>-<作业号>.out`，每个任务一行 `TASK_DONE`，含成功数和每步用时。

## 汇总

```bash
/projects/Zeroshot/envs/libero-eval-v1/bin/python summarize_four_conditions.py --eval-root /projects/Zeroshot/runs/libero-4cond-v1-eval
```

生成 `results.md`：原指令成功率、测试换说法成功率、换说法差距，以及各条件和"不增强"的配对差（都是 3 个种子的均值 ± 标准差）。

## 本机评测（可选）

```powershell
D:\ntu_related\dissertation\Zero_shot\training_cache\libero_native_env_v1\Scripts\python.exe deployment\libero_four_conditions_eval_v1\evaluate_four_conditions.py --runs-root <放 policy 的文件夹> --output-root reports\libero_four_conditions_eval_v1 --names <运行名> --parallel 10
```

`<放 policy 的文件夹>\<运行名>\` 里需要有 `policy_final.pt` 和 `report.json`。

## 限制

- 目标域监督训练，不是零样本。
- 测试换说法每条只有 5 个回合，单条说法的成功率波动大；主要看 25 个回合合起来的差距。
- 集群上的评测速度还没实测，以第一个作业的日志为准。
