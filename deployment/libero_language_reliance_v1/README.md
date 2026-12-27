# 语言依赖度评测包（libero_language_reliance_v1，2026-12-16）

方案：`docs/LANGUAGE_RELIANCE_PLAN_20261216.md`。只评测，不训练。

给 18 个已训练好的模型（Spatial / Object / Goal × 不增强、换说法 × 种子 42/43/44）换成**错指令**（同套件下一个任务的原指令）或**空指令**，
其余（初始状态 0–49、随机数、步数上限）和原评测完全相同，可以和已有的原指令结果逐回合配对。

- 共 9 个作业（groups.json），每个作业 = 一个套件 × 一个种子的 2 个模型，约 7 小时。
- 模型来自 `runs/libero-4cond-v1/<运行名>/policy_final.pt`（已在集群上，不需要上传）。
- 原指令结果来自 `runs/libero-4cond-v1-eval/`。
- 输出：`runs/libero-language-reliance-v1/<运行名>/`；全部完成后自动生成 `results.md`。

## 步骤（在集群项目文件夹 /projects/Zeroshot 里）

1. 上传并解压 zip，得到 `libero_language_reliance_v1/`。
2. `cd libero_language_reliance_v1 && bash check.sh`，看到 `package files OK` 和 `CHECK OK`。
3. `bash submit_next.sh`：一次最多补满 5 个作业。以后每天运行一次，直到显示 `ALL 9 GROUPS COMPLETE`。
4. 看结果：`cat /projects/Zeroshot/runs/libero-language-reliance-v1/results.md`

日志：`logs/language-reliance-g<K>-<作业号>.out`。超时的组重新运行 submit_next.sh 会接着评测（已完成的任务自动跳过）。
