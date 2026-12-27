# 十个种子扩展训练（2026-12-19）

计划和统计规则：`docs/TEN_SEED_PLAN_20261219.md`。LIBERO 目标域监督训练，不是零样本。

- 28 次训练 = Object / Goal × 不增强 / 换说法 × 种子 45–51，分成 8 个作业（`chunks.json`）。
- 训练脚本和数据与 `libero_four_conditions_v1` 逐字节相同；两个大数据文件直接链接集群上已有的，不重新上传。
- 模型放在 `runs/libero-4cond-v1/<运行名>/`，和旧种子在一起；名字不同，不会覆盖旧结果。每个约 0.5 GB，共约 15 GB。
- 每次训练约 2.2 小时，4 次一组约 9 小时；同时 2 个作业，全部约 1.5 天（不含排队）。

用法：`bash setup.sh`（只需一次，看到 CHECK OK）→ `bash submit_next.sh`（每天一次，直到 ALL 8 CHUNKS COMPLETE）。
日志：`logs/ten-seeds-c<组>-<作业号>.out`。
