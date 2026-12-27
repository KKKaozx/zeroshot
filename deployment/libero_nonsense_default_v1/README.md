# 两种非指令 + 适配器输出（2026-12-23）

补充 `libero_empty_default_v1`：那边测空指令，这边测 "do something" 和 "xxx"，并记录适配器输出。只评测，不训练。

- 26 个 LIBERO-Goal 模型，和空指令评测相同。
- 回合：10 个场景 x 状态 0-9 x 2 句 = 每个模型 200 个，每个回合跑满 300 步。
- 不跑回合：每个场景的第一帧上，适配器输出的内积和第一段动作（说明见 `evaluate_nonsense.py` 开头）。
- 2 个作业，每个 12-14 个模型。估计每个 5-8 小时，没有在 A40 上实测；超时后重新运行 submit_next.sh 会接着跑。
- 输出：`runs/libero-nonsense-default-v1/`，汇总在 `results.md`。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`。
