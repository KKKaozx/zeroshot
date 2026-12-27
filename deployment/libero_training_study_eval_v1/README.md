# 训练研究的评测包（2026-12-26）

只评测，不训练。第 K 组对应 `libero_training_study_v1` 的第 K 个训练作业。

- 第 0–4 组：措辞研究，每组 4 个模型 × 1,380 个回合。
- 第 5–7 组：碗少的模型和同种子的旧不增强模型，每个 600 个回合（空指令 500，原指令 100），记录手在前 48 步的路线。
- 第 8–12、13–15 组：第二阶段，写好的条件满足、训练完成后才用。

用法：`bash check.sh`（一次，看到 CHECK OK）→ 训练作业完成后 `bash submit_next.sh`，直到 ALL EVALUATIONS COMPLETE。
输出：`runs/libero-training-study-v1-eval/`；`results.md` 只有进度，没有结果。
