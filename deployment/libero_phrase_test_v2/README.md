# 词组实验，第二版（2026-12-25，按第 18 封邮件修改；第一版没有运行过，不再使用）

方案和预测：`docs/PHRASE_TEST_PROTOCOL_20261225_en.md`；修改：`docs/PHRASE_TEST_NOTE_20261225_zh.md`。只评测，不训练。

- 20 个 LIBERO-Goal 模型 = 不增强 / 换说法 x 种子 42-51。每个模型 635 句、2,535 个回合。
- 10 个作业，每个作业一个种子的两个模型，两个进程同时跑，约 7-8 小时（十个种子的评测每个模型 1,750 个回合，实测 4.3-5.5 小时）。
- 输出：`runs/libero-phrase-test-v2/`。`results.md` 只有进度，不显示结果。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`（要运行两次以上：每人最多 5 个作业）。
