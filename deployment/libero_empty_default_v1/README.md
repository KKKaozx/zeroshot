# 空指令评测（2026-12-23）

规则和预测：`docs/DEFAULT_EXPLANATION_PREDICTIONS_20261223_zh.md` 第 5、6 节。只评测，不训练。

- 26 个 LIBERO-Goal 模型：不增强 / 换说法 x 种子 42-51（20 个），反事实 / 两者合用 x 种子 42-44（6 个）。
- 每个模型 10 个场景 x 初始状态 0-49，空指令，每个回合跑满 300 步。
- 4 个作业，每个 6-8 个模型。估计每个 5-8 小时，没有在 A40 上实测；超时后重新运行 submit_next.sh 会接着跑。
- 输出：`runs/libero-empty-default-v1/`，汇总在 `results.md`。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`。
