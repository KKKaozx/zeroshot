# 从句检验（2026-12-27）

方案和预测：`docs/CLAUSE_TEST_PROTOCOL_20261227_en.md`。只评测，不训练。

- 20 个 LIBERO-Goal 模型 = 不增强 / 换说法 x 种子 42-51。每个模型 90 句、900 个回合（任务 3、4、7，状态 25-34）。
- 10 个作业，每个作业一个种子的两个模型，两个进程同时跑，约 2 小时（按词组实验的实测速度估计）。
- 输出：`runs/libero-clause-test-v1/`。`results.md` 只有进度，不显示结果。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`（要运行两次以上：每人最多 5 个作业）。
