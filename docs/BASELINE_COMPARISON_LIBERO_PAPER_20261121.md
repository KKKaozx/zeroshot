# Baseline comparison: our four conditions vs the LIBERO paper (2026-11-21)

Requested in the teacher's 9th email (2026-11-17): compare our best condition with the published baselines in the LIBERO paper.

## Sources

**LIBERO paper:** B. Liu, Y. Zhu, C. Gao, Y. Feng, Q. Liu, Y. Zhu, P. Stone, "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning", arXiv 2306.03310v2.
- Venue: NeurIPS 2023, Datasets and Benchmarks track (confirmed 2026-12-02: neurips.cc/virtual/2023/poster/73415 and Peter Stone's publication page). The teacher's email says CoRL 2023.
- Numbers below were copied from the arXiv HTML (v2) Table 2 and Table 8 and checked against the page text on 2026-11-21.

**LOTUS:** Wan et al., "LOTUS: Continual Imitation Learning for Robot Manipulation Through Unsupervised Skill Discovery", arXiv 2311.02058 (ICRA 2024).
- LOTUS is a separate, later paper. It is not part of the LIBERO paper.
- The string "MTBC" does not appear in the arXiv HTML full text of either paper (searched 2026-12-02). The LIBERO paper's multitask baseline is called **MTL**.

## What the LIBERO paper's numbers mean

- **MTL** (multitask learning): "the agent learns all tasks in the sequence simultaneously" (Appendix D). The paper calls it the approximate upper bound for lifelong learning.
  - Reported as one number per suite, printed in the **AUC column** (FWT and NBT are blank). The paper text does not say how it is computed.
  - The official code (`algos/multitask.py`, `main.py`) records two candidates: the success rate averaged over the training epochs, and the final success rate of the best checkpoint. I could not determine which one is printed.
  - The training setup is the same kind as ours (one policy trained jointly on all 10 tasks of a suite). **MTL is the closest baseline, but the metric is not confirmed to be identical to our final success rate.**
- **SeqL / ER / EWC / PackNet** are lifelong (sequential) learning methods, reported as FWT / NBT / AUC.
  - These are averages over a task sequence and over training epochs, not the success rate of one final jointly trained policy.
  - They should not be put in the same column as our success rates.

### Protocol differences

| | LIBERO paper (MTL) | Ours (four conditions) |
|---|---|---|
| Cameras | agentview + wrist (eye-in-hand), 128×128 (official config `configs/data/default.yaml`) | agentview only, 128 → 224, frozen DINO features |
| Robot state | gripper + joint states | 7 joints + 2 fingers (standardised) |
| History | 10-frame sequence (`seq_len: 10`) | none |
| Language | pretrained BERT embedding | CLIP text encoder |
| Policy head | BC with GMM | diffusion policy (16-step chunk, execute 4) |
| Checkpoint | best of evaluations every 5 epochs (Robomimic convention), so optimistic | final checkpoint (60k updates), no selection |
| Episodes | 20 rollouts per task, max 600 steps | 50 rollouts per task (original instruction), official max steps 220 / 280 / 300 / 520 |
| Seeds | 3 | 3 (LIBERO-10: 1) |

The wrist camera and the best-checkpoint selection should favour the LIBERO-paper numbers, and history probably does too. The longer step limit (600) also gives their policies more time. If their number is an average over training epochs, that would lower it instead.

## Comparison table (success rate, %)

| Method | Spatial | Object | Goal | LIBERO-10 (Long) |
|---|---|---|---|---|
| LIBERO MTL, ResNet-RNN | 61 ± 0 | 10 ± 3 | 59 ± 0 | 20 ± 1 |
| LIBERO MTL, ResNet-T | 83 ± 0 | 54 ± 2 | 80 ± 1 | 48 ± 1 |
| LIBERO MTL, ViT-T | 79 ± 1 | 78 ± 2 | 82 ± 1 | 46 ± 0 |
| **Ours, best condition** (3-seed mean ± sd) | 11.1 ± 10.8 (counterfactual)¹ | **43.4 ± 6.6 (none)** | **41.2 ± 15.9 (paraphrase)** | 0.8 (counterfactual, 1 seed) |
| Ours, no augmentation | 10.7 ± 4.8 | 43.4 ± 6.6 | 31.8 ± 12.2 | 0.2 (1 seed) |
| VLA-Adapter Pro (reference: 2 cameras + state, 0.5B VLM; our eval) | 99.4 | 98.6 | 96.6 | 94.2 |

Notes:
- LIBERO ± values are standard errors over 3 seeds. Ours are sample standard deviations over 3 seeds.
- ¹ On Spatial, all four conditions are within seed noise (10.7 / 9.8 / 11.1 / 11.0). The "best condition" row picks the highest mean on the test results themselves, so it is optimistic; all four conditions should be reported.
- Our numbers use the original instruction. Held-out paraphrase results are in docs/LIBERO_FOUR_CONDITIONS_SEEDS_20261119.md.
- VLA-Adapter numbers are from docs/VLA_ADAPTER_EVAL_20261117.md (1 run, official checkpoints).

## Reading

1. **Object.** Ours (43.4%) is far above MTL ResNet-RNN (10%) and somewhat below MTL ResNet-T (54%). This is the "competitive with some baselines" point the teacher expected, despite one camera, no history and no checkpoint selection.
2. **Goal.** Our best condition (paraphrase augmentation, 41.2%) is below all MTL baselines (59–82%), with large seed variance.
3. **Spatial and LIBERO-10.** Far below the baselines. The Spatial GIF check found grasp-precision failures, and LIBERO-10 is a floor result. Both are consistent with the missing wrist camera and history, which the LIBERO baselines have.
4. **Fair-comparison caveat.** The LIBERO MTL setup has two cameras, a 10-frame history and best-checkpoint selection. The gap is therefore partly explained by input and protocol, not only by the method.

## Lifelong-learning numbers (context only, not success rates of one policy)

ResNet-T, from LIBERO Table 2, FWT / NBT / AUC (higher FWT and AUC are better; lower NBT is better):

| Algo | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| SeqL | 0.72 / 0.81 / 0.20 | 0.78 / 0.76 / 0.26 | 0.77 / 0.82 / 0.22 | 0.54 / 0.63 / 0.15 |
| ER | 0.65 / 0.27 / 0.56 | 0.67 / 0.43 / 0.44 | 0.64 / 0.34 / 0.49 | 0.48 / 0.32 / 0.32 |
| EWC | 0.23 / 0.33 / 0.06 | 0.56 / 0.69 / 0.16 | 0.32 / 0.48 / 0.06 | 0.13 / 0.22 / 0.02 |
| PackNet | 0.55 / 0.07 / 0.63 | 0.60 / 0.17 / 0.60 | 0.63 / 0.06 / 0.75 | 0.22 / 0.08 / 0.25 |

LOTUS (Table I of its paper, 3 seeds, mean ± s.e., %) reports only on LIBERO-Object, LIBERO-Goal and LIBERO-50, in a continual-learning split (6 base tasks + 4 new ones):
- LIBERO-Object: FWT 74 / NBT 11 / AUC 65.
- LIBERO-Goal: FWT 61 / NBT 30 / AUC 56.

This is not the same task setup as ours, so it is not a direct comparison.
