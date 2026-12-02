# Four conditions: seeds 42 / 43 / 44 (final, 2026-11-21)

Teacher's 9th email (2026-11-17) asked for seeds 43 and 44 on Spatial, Object and Goal. LIBERO-10 stays seed 42 only and is reported as a floor result.

Numbers are success rates in %, original instruction / held-out paraphrase. Original uses 500 episodes, paraphrase 250.

## Spatial

| Condition | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| none | 7.6 / 8.4 | 16.2 / 10.8 | 8.4 / 3.6 | 10.7±4.8 / 7.6±3.7 |
| paraphrase | 8.8 / 9.2 | 13.0 / 12.8 | 7.6 / 7.2 | 9.8±2.8 / 9.7±2.8 |
| counterfactual | 10.2 / 7.6 | 22.4 / 11.2 | 0.8 / 1.2 | 11.1±10.8 / 6.7±5.1 |
| combined | 6.0 / 6.0 | 15.2 / 20.8 | 11.8 / 8.0 | 11.0±4.7 / 11.6±8.0 |

Note (s43, eval job 1744120):
- Every condition is higher than at s42, roughly doubling.
- The seed-to-seed spread (e.g. none 7.6 → 16.2) is as large as the gaps between conditions. On Spatial, the small condition differences are probably seed noise; seed 44 will confirm.
- s44 (eval job 1745144): counterfactual fell to 0.8 / 1.2 (from 22.4 at s43). Spatial differences between conditions are within seed noise.

## Object

| Condition | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| none | 43.4 / 43.6 | 36.8 / 33.2 | 50.0 / 43.6 | 43.4±6.6 / 40.1±6.0 |
| paraphrase | 36.6 / 32.0 | 35.6 / 38.4 | 27.2 / 28.0 | 33.1±5.2 / 32.8±5.2 |
| counterfactual | 21.6 / 14.8 | 43.0 / 26.4 | 36.8 / 22.0 | 33.8±11.0 / 21.1±5.9 |
| combined | 9.0 / 12.8 | 24.0 / 23.6 | 4.0 / 8.0 | 12.3±10.4 / 14.8±8.0 |

Note (s43, eval job 1744267):
- Combined is the lowest condition in both seeds (9.0 and 24.0).
- The s42 counterfactual drop on the original instruction (21.6) does not repeat at s43 (43.0).
- Counterfactual is still below none on paraphrases in both seeds (14.8 vs 43.6; 26.4 vs 33.2).
- s44 (eval job 1746362): on the original instruction, paraphrase and combined are below none in all 3 seeds; counterfactual is below none in 2 of 3 (s43 is +6.2). (Corrected 2026-12-02: an earlier version said every augmentation was lower in all 3 seeds.)
- Combined is far below none in all 3 seeds.
- Counterfactual is below none on paraphrases in all 3 seeds.
- On Object, no augmentation has a higher 3-seed mean than none. Possible reason, not tested: the target object is always placed in the same target region, so the scene gives the task away.

## Goal

| Condition | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| none | 18.0 / 13.2 | 41.2 / 36.8 | 36.2 / 26.4 | 31.8±12.2 / 25.5±11.8 |
| paraphrase | 26.4 / 24.0 | 58.0 / 53.6 | 39.2 / 36.8 | 41.2±15.9 / 38.1±14.8 |
| counterfactual | 11.0 / 10.4 | 31.0 / 27.2 | 51.0 / 34.4 | 31.0±20.0 / 24.0±12.3 |
| combined | 9.8 / 6.4 | 36.6 / 36.0 | 28.8 / 22.0 | 25.1±13.8 / 21.5±14.8 |

Note (s43, eval job 1744328):
- Paraphrase augmentation is the best condition in both seeds:
  - s42: +8.4 / +10.8 over none.
  - s43: +16.8 / +16.8 over none.
- Counterfactual is below none in both seeds (s42 −7.0 / −2.8; s43 −10.2 / −9.6).
- Goal is the suite where the instruction is the only task cue; VLA-Adapter also lost 22 points on paraphrases only here (docs/VLA_ADAPTER_EVAL_20261117.md).
- s43 is about 2x s42 for every condition, so absolute levels vary a lot by seed. The paired within-seed differences are the more reliable comparison.

## LIBERO-10 (seed 42 only, floor result)

| Condition | s42 |
|---|---|
| none | 0.2 / 0.4 |
| paraphrase | 0.2 / 0.4 |
| counterfactual | 0.8 / 2.0 |
| combined | 0.2 / 0.8 |

## Paired differences vs none (same seed), percentage points

Each cell: s42, s43, s44 → mean. Original instruction / paraphrase. "3/3" = same sign in all seeds.

| Suite | Condition | Original | Paraphrase |
|---|---|---|---|
| Object | paraphrase | -6.8, -1.2, -22.8 → -10.3 (3/3 lower) | -11.6, +5.2, -15.6 → -7.3 |
| Object | counterfactual | -21.8, +6.2, -13.2 → -9.6 | -28.8, -6.8, -21.6 → -19.1 (3/3 lower) |
| Object | combined | -34.4, -12.8, -46.0 → -31.1 (3/3 lower) | -30.8, -9.6, -35.6 → -25.3 (3/3 lower) |
| Goal | paraphrase | +8.4, +16.8, +3.0 → +9.4 (3/3 higher) | +10.8, +16.8, +10.4 → +12.7 (3/3 higher) |
| Goal | counterfactual | -7.0, -10.2, +14.8 → -0.8 | -2.8, -9.6, +8.0 → -1.5 |
| Goal | combined | -8.2, -4.6, -7.4 → -6.7 (3/3 lower) | -6.8, -0.8, -4.4 → -4.0 (3/3 lower) |
| Spatial | paraphrase | +1.2, -3.2, -0.8 → -0.9 | +0.8, +2.0, +3.6 → +2.1 (3/3 higher) |
| Spatial | counterfactual | +2.6, +6.2, -7.6 → +0.4 | -0.8, +0.4, -2.4 → -0.9 |
| Spatial | combined | -1.6, -1.0, +3.4 → +0.3 | -2.4, +10.0, +4.4 → +4.0 |

## Conclusions (3 seeds)

1. **Goal, paraphrase augmentation helps in every seed.**
   - Original instruction: +8.4, +16.8, +3.0.
   - Held-out paraphrase: +10.8, +16.8, +10.4.
   - Goal is the suite where language is the only task cue (checked in the BDDL files: all 10 tasks have identical initial scenes).
2. **Combined is below none in every seed on both Object and Goal.**
3. **Counterfactual (null-action target) is not consistently harmful.**
   - The seed-42 drop repeats on Object paraphrase (3/3 lower).
   - It does not repeat on the Object original instruction (s43 +6.2) or on Goal (s44 +14.8 / +8.0).
   - Its seed variance is the largest of any condition (Spatial 0.8–22.4, Goal 11–51).
   - The "do not move" hypothesis was never tested directly. These results neither confirm nor rule it out; report the effect as unstable across seeds.
4. **Object: no augmentation raises the 3-seed mean.** The reason is not tested.
5. **Spatial: the differences are small compared with the seed spread.** Absolute levels are low (≈7–12%). The s42 GIF check (one model) showed failed grasps on the correct bowl.
6. Seed-to-seed spread of absolute levels is large (Goal none 18–41), so paired within-seed differences are the right comparison.
7. **Statistical caution.** With 3 seeds, "3/3 same sign" alone gives p = 0.25 (two-sided sign test), and 18 differences are listed above. These are consistent trends, not significant effects.
8. Seed 43/44 numbers were copied from the cluster logs (RUN_DONE lines, rounded to 0.1%); the raw files are still on the cluster.
