# VLA-Adapter official checkpoints on our paraphrase eval (2026-11-17)

Setup:
- Checkpoints: VLA-Adapter `LIBERO-{Spatial,Object,Goal,Long}-Pro` (Hugging Face), code at commit 23fa0c9.
- Evaluator: `deployment/vla_adapter_eval_v1/evaluate_vla_adapter.py`, run locally (RTX, Windows).
- Episodes per task: 75, same protocol as the four-condition eval.
  - 50 episodes use the original instruction (init states 0–49).
  - 25 episodes use 5 held-out paraphrases × 5 (paraphrase k uses states 5k..5k+4).
- Texts: same `eval_texts.json`, sha256 f10af7e8….
- Raw results: `reports/vla_adapter_eval_local/vla_adapter_LIBERO-*-Pro/`.

| Suite | Original (500 eps) | Paraphrase (250 eps) | Original on the same 250 states | Gap (para − orig-same-states) | Paper reports |
|---|---|---|---|---|---|
| Spatial | 99.4% | 98.4% | 99.6% | −1.2 | 99.6% |
| Object | 98.6% | 99.2% | 97.6% | +1.6 | 99.6% |
| Goal | 96.6% | **74.4%** | 96.4% | **−22.0** | 98.2% |
| LIBERO-10 | 94.2% | 91.6% | 93.6% | −2.0 | 96.4% |

Our model (seed 42, no augmentation), original / paraphrase:

| Suite | Original | Paraphrase |
|---|---|---|
| Spatial | 7.6% | 8.4% |
| Object | 43.4% | 43.6% |
| Goal | 18.0% | 13.2% |
| LIBERO-10 | 0.2% | 0.4% |

## Findings

1. **Our evaluator reproduces the published numbers.** Original-instruction rates are within 0.2–2.2 points of the paper.
2. **Paraphrases hurt only on Goal (−22 points on identical init states).**
   - All 10 Goal tasks have identical initial scenes (checked in the BDDL files), so the instruction is the only cue for which task to do.
   - In Spatial the object layout differs per task, and in Object the target is always in the same target region. The scene can therefore give the task away. This is a plausible explanation, not a tested one.
3. **Goal failures are concentrated on particular wordings:**
   - "put the wine bottle on top of the cabinet": original 23/25 vs paraphrase 1/25 on the same states.
   - "Could you kindly slide the plate..." 0/5; the four "push" wordings got 3, 5, 4 and 5 out of 5.
   - "Please put the bowl on top of the stove" 0/5; the other four wordings got 4-5 out of 5.
   - Each wording uses its own 5 init states, so wordings are not compared on identical states. The original instruction got 25/25 on these states in both tasks.
   - "take the bowl and put it on the plate" 2/5.
4. This agrees with LIBERO-PRO / LIBERO-Plus: near-saturated LIBERO models rely on visual context and are brittle to instruction wording when language is the deciding cue.

(Answered in the next section.)

## Failure GIFs (Goal, replayed 2026-11-17)

Method:
- Replayed failed paraphrase episodes on the same init states with `--only-episodes`, plus the original instruction on the same states.
- Output: `reports/vla_adapter_eval_local/goal_paraphrase_gifs_task{2,3,4,6,8}/`, each with a `sheet.png`, plus `goal_paraphrase_failures_zoom.png`.
- The 13 paraphrase episodes were chosen because they had failed, so 0/13 only shows that the failures replay. It is not a success rate. The 7 original-instruction episodes all succeeded (not every paraphrase state has an original replay).
- Frames were inspected by eye for task 8 (all 5 failures) and for one failure each of tasks 2, 3, 4 and 6.

Two failure types:

1. **Does a different Goal task (keyword capture).**
   - Task 8, "...wine bottle on (the) top of the cabinet": picks the bottle and pushes it into the **wine rack**, i.e. does task 7. This happened in 3 of the 5 replayed failures; in the other 2 ("...if you could" and "atop the cabinet") the arm stayed around the bowl/drawer area.
   - Task 4, "Please put the bowl on **top of** the stove": carries the bowl to the **top of the cabinet**, i.e. does task 5 ("put the bowl on top of the cabinet").
2. **Hesitation / dithering until timeout.**
   - Tasks 2, 3 and 6: the arm reaches the right object but hovers or re-grasps.
   - Gripper switches in the replayed failures of tasks 2, 3 and 6 are 17–37, against 0–2 for the replayed successes. Over the whole Goal run the median is 17 for failures (81 episodes) and 1 for successes (669), with overlap (successes go up to 24; failures also run longer).
   - With "slide the plate", the robot grasps or lifts the plate instead of pushing it.

Reading: the same model succeeds on the same init states with the original wording, so the drop comes from the wording. The task 4 and task 8 videos look like the policy falls back to another trained task. That is an interpretation of a few videos, not a tested mechanism.
