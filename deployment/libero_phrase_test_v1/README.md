# 词组实验（2026-12-25）

方案和预测：`docs/PHRASE_TEST_PROTOCOL_20261225_en.md`。只评测，不训练。

- 20 个 LIBERO-Goal 模型 = 不增强 / 换说法 x 种子 42-51。每个模型 375 句、1,755 个回合。
- 10 个作业，每个作业一个种子的两个模型，两个进程同时跑，约 5-6 小时（十个种子的评测每个模型 1,750 个回合，实测 4.3-5.5 小时）。
- 输出：`runs/libero-phrase-test-v1/`。`results.md` 只有进度，不显示结果。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`（要运行两次以上：每人最多 5 个作业）。
