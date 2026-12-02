# VLA-Adapter 官方 LIBERO 模型的配对评测（不训练）

目的：用和四条件实验**完全相同**的评测方式（每个任务原指令 50 次 + 5 条测试换说法各 5 次），评测 VLA-Adapter（arXiv 2509.09372，MIT 开源）官方放出的 4 个 LIBERO Pro 模型。看两件事：

1. 先进结构在原指令下能到多少（和作者报告的 99.6 / 99.6 / 98.2 / 96.4% 核对）；
2. 它对训练中没见过的说法稳不稳。

背景和选择理由见 `docs/OPEN_SOURCE_ARCH_SURVEY_20261117.md`。

## 文件

| 文件 | 作用 |
|---|---|
| `evaluate_vla_adapter.py` | 评测程序。模型输入和动作处理全部调用 VLA-Adapter 自己的代码 |
| `eval_texts.json` | 指令文字，和四条件评测包里的是同一个文件（sha256 相同） |
| `requirements_eval.txt` | 环境版本，取自 VLA-Adapter 仓库的 `our_envs.txt` |
| `setup_env.sh` | 集群登录节点上运行一次：建环境、解压源码、下载 4 个模型 |
| `job_eval.sh` | 一个作业评测一个套件 |
| `vla_adapter_src_23fa0c9.tar.gz` | VLA-Adapter 源码（固定版本 23fa0c9，去掉了视频和日志） |

## 和官方评测脚本的关系

和 `experiments/robot/libero/run_libero_eval.py` 相同的地方：
- 两个相机（远景 + 腕部），渲染 256，旋转 180°，JPEG 编解码后缩放到 224，中心裁剪；
- 8 维状态；一次输出 8 步并全部执行；夹爪二值化并翻转符号；
- 先等 10 步；最多 220 / 280 / 300 / 520 步；50 个官方初始状态。

不同的地方：
- 指令换成我们的原指令和 5 条测试换说法。原指令和官方 `task.language` 一样。
- 每个回合开始前都 `env.seed(0)`（官方只在建环境时一次），这样结果和回合顺序无关。
- 每步用 `env.check_success()` 判断成功（官方用 `done`，含义相同）。

模型输出是确定的（L1 回归，没有采样），同一初始状态上不同指令之间严格配对。

## 集群上怎么跑

1. 上传并解压（本机 PowerShell）：

```bash
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\vla_adapter_eval_v1_<日期>.zip" "<用户名>@<集群地址>:/projects/Zeroshot/"
```

2. 在登录节点建环境、下载模型（需要联网，约 18 GB）：

```bash
cd /projects/Zeroshot && unzip -o vla_adapter_eval_v1_<日期>.zip && cd vla_adapter_eval_v1 && bash setup_env.sh
```

最后应显示 `SETUP OK`。

3. 先跑一个小测试（Spatial，每个任务 7 个回合、最多 40 步）：

```bash
sbatch --job-name=vla-smoke --output=/projects/Zeroshot/logs/vla-adapter-eval-smoke-%j.out job_eval.sh libero_spatial --smoke
```

4. 正式评测，每个套件一个作业：

```bash
for S in libero_spatial libero_object libero_goal libero_10; do sbatch --job-name=vla-$S --output=/projects/Zeroshot/logs/vla-adapter-eval-$S-%j.out job_eval.sh $S; done
```

结果在 `runs/vla-adapter-eval/vla_adapter_LIBERO-*-Pro/`，日志里有 `TASK_DONE` 和 `RUN_DONE`。

## 本机怎么跑

```bash
cd D:\ntu_related\dissertation\Zero_shot && training_cache\vla_adapter_env\python.exe deployment\vla_adapter_eval_v1\evaluate_vla_adapter.py --vla-root training_cache\vla_adapter_src --checkpoint training_cache\vla_adapter_ckpt\LIBERO-Spatial-Pro --suite libero_spatial --libero-root training_cache\libero_author_8f1084e --output-root reports\vla_adapter_eval_local --tasks 0
```
