# 训练研究：措辞研究 + 碗条件（2026-12-26）

LIBERO-Goal 目标域监督训练，不是零样本。方案：`docs/TRAINING_STUDY_PROTOCOL_20261225_en.md` 和 `docs/TRAINING_STUDY_NOTE_20261226_zh.md`。

- **第一阶段**（8 个作业，30 次训练）：第 0–4 组 = 四套训练指令 × 种子 42–46；第 5–7 组 = 碗少 × 种子 42–51。
- **以后可能用**：第 8–12 组 = 措辞研究第二步；第 13–15 组 = 多练开炉子。都有写好的条件，满足时才提交。
- 每次训练 6 万次更新，约 2.2 小时。模型每个约 0.5 GB。输出：`runs/libero-training-study-v1/`，不改动旧结果。
- 训练程序由 `libero_ten_seeds_v1` 改成；在处理器上核对过，相同条件下和旧程序训练出的权重逐位相同。

用法：`bash setup.sh`（一次，看到 CHECK OK）→ `bash submit_next.sh`（每天一次，直到 ALL TRAININGS COMPLETE）。
