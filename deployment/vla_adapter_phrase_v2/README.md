# VLA-Adapter 的词组实验，第二版（2026-12-25，按第 18 封邮件修改）

- 方案：`docs/PHRASE_TEST_PROTOCOL_20261225_en.md`；修改和预测：`docs/PHRASE_TEST_NOTE_20261225_en.md`。第一版（vla_adapter_phrase_v1）没有运行过，不再使用。
- `evaluate_para.py` 和 LIBERO-Para 评测用的程序逐字节相同；只换了句子文件（705 句）和初始状态（5-9）。
- 运行：`run_local_phrase.ps1`。结果：`reports/formal_vla_phrase_v2_20261225/`。3,525 个回合，约 10 小时；内部表示约 11 GB（D 盘）。
- 分析：`tools/phrase_test_analysis_v2_20261225.py vla <结果文件夹>`，全部跑完才能运行。
