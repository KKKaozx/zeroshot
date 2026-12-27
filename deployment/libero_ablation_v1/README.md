# 消融实验包（2026-12-20）

计划：`docs/LIBERO_ABLATION_PLAN_20261220.md`。LIBERO 目标域监督训练，不是零样本。

- **适配器层数**：4 / 2 / 0 层 × Goal / Object × 种子 42、43、44，不增强（18 次训练）。另外用种子 42 重跑 8 层各一次（2 次），只为了画学习曲线。
- **CLIP 图像编码器**：Spatial / Object / Goal × 不增强 / 组合增强 × 种子 42（6 次训练）。
- 种子 42 的 14 次训练多存 3 个中间模型（1.5 万、3 万、4.5 万次更新，fp16），用来画成功率曲线。
- 共 26 次训练，分成 9 个训练作业和 9 个评测作业。模型约占 25 GB。
- 输出：`runs/libero-ablation-v1/`（模型）、`runs/libero-ablation-v1-eval/`（评测，`results.md` 自动更新）。不改动任何旧结果。

用法：`bash setup.sh`（一次，看到 CHECK OK）→ `bash submit_next.sh`（每天一次，直到 ALL ABLATIONS COMPLETE）。
日志：`logs/ablation-train<K>-<作业号>.out`、`logs/ablation-eval<K>-<作业号>.out`。
