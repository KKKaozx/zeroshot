# VLA-Adapter 的词组实验（2026-12-25）

- 方案和预测：`docs/PHRASE_TEST_PROTOCOL_20261225_en.md`。
- `evaluate_para.py` 和 LIBERO-Para 评测用的程序逐字节相同；只换了句子文件（445 句）和初始状态（5-9）。
- 运行：`run_local_phrase.ps1`。结果：`reports/formal_vla_phrase_20261225/state<S>_task<T>.jsonl`。约 6 小时；内部表示约 7 GB（D 盘）。
- 分析：`tools/phrase_test_analysis_20261225.py vla <结果文件夹>`，全部跑完才能运行。
