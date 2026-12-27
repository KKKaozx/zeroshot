# VLA-Adapter × LIBERO-Para：混淆表和预测检验的数据采集

- 预测（已发给老师，不再改）：`docs/COMPETING_TASK_PREDICTIONS_20261220_en.md`，指纹在 `docs/_email12/predictions_sent_sha256.txt`。
- 运行：`run_local_para.ps1`。结果：`reports/formal_vla_para_20261220/state<S>_task<T>.jsonl`，一行一个回合。
- 数据：`training_cache/libero_para_20261220/`（LIBERO-Para，MIT）。4,092 个 BDDL 都核对过：除指令一行外与原任务相同（`tools/check_libero_para_20261220.py`）。
- 歧义名单：词语规则 `ambiguous_list.json`（291 条，271 种句子；2026-12-20 由最初的 622 条收窄，在模型标注、任何 LIBERO-Para 回合和差距计算之前）；模型标注 `ambiguous_llm.json`（687 种）。两者 kappa 只有 0.077（`ambiguity_agreement.json`），都不当作可靠标签。
- 第三次标注：`ambiguity_sample/`（200 句，提示词 part1–4.txt，答案存 answer1–4.txt，`key.json` 含旧标注，不要发给模型）；规则写在 `tools/ambiguity_sample_20261220.py` 开头，看到答案之前已固定。结果（`run_second/`，主）：词语规则 kappa 0.549，Qwen 0.166；第一段用开思考的那份（`run_first/`）是 0.526 / 0.204。详见 `ambiguity_sample/NOTES.md`。
- 方案第 2 版：`docs/COMPETING_TASK_PREDICTIONS_v2_20261220_en.md`。发给老师之前不算任何预测指标。
- 内部表示：`reports/formal_vla_para_20261220/repr/`（C、D、E 每回合一个 npz，共约 62 GB；B 在 `repr/language/`，已存好）。
- 本文件夹的程序不计算任何预测指标。

## 跑之前定好的细节（预测文件里没写到的）

1. **重复的句子**：同一任务里有 203 条文字完全重复。每种文字只跑一次，重复的条目使用同一个结果。主分析仍按 4,092 条，另报告去重后的结果。
2. **"动了"的标准**：物体离开原位超过 3 cm；抽屉滑动超过 2 cm；炉子旋钮转动超过 0.1 弧度。
3. **没有完成任何任务的失败**怎么分：
   - 本任务要动的东西动了 → "动了对的物体"（即使还动了别的）；
   - 只动了别的 → "动了错的物体"；都没动 → "什么都没动"。
   - 本任务要动的东西：0 中间抽屉；1 顶层抽屉或碗；2 盘子；3、4、5 碗；6 奶酪；7、8 酒瓶；9 炉子旋钮。
4. **相同状态**：每个任务用自己的官方初始状态 0–4。十个任务的场景相同，但同一编号的状态在不同任务里物体位置有几厘米的差别。
5. **TF-IDF**：单词、小写，逆文档频率只用十条原指令计算。

## 和预测文件的一处出入

预测文件写"The policy output is deterministic"。模型和物理仿真确实每次相同，但腕部相机的渲染偶尔有差别，所以同一回合重跑时步数可能差几步。重跑 300 个旧回合，1 个成败改变（0.3%）；其中 250 个换说法回合里 30 个路径不完全相同。

