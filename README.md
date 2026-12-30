# What do language-conditioned robot policies do when a paraphrase fails?

[中文版](README_zh.md)

A robot policy can complete "put the bowl on the plate" and then fail when the same request is worded differently.
This project studies **what the robot actually does in those failures**, and how training and instruction handling can reduce them.
It is an MSc dissertation project at Nanyang Technological University (in progress). All robot experiments run in the LIBERO simulator (MuJoCo).

![A paraphrase becomes less similar to the original instruction from left to right; the robot increasingly puts the bowl on the cabinet instead](docs/figures/default_task_by_similarity.png)

*VLA-Adapter on LIBERO-Para. The further a paraphrase is from the original wording (left to right), the more often the robot performs one particular other task: putting the bowl on top of the cabinet.*

## Main results so far

| Question | Result | Details |
|---|---|---|
| What happens when a paraphrase fails? (VLA-Adapter, 19,490 episodes) | In 35% of the failed paraphrases the robot performs another trained task. In 75% of these it is the same "default" task, mostly not the most similar one. | [results](docs/COMPETING_TASK_RESULTS_20261222_en.md) |
| Can a single phrase redirect the robot? (own policy, 20 models, 50,700 episodes) | Replacing "onto" by "on top of" raises wrong executions of the cabinet task from 1.0% to 36.2% in the ten models trained without augmentation, with the same direction in every seed. Three other phrases have no detectable effect. | [results](docs/PHRASE_TEST_RESULTS_OWN_20261227_en.md) |
| Does the phrase act even when it is not part of the command? (18,000 episodes) | Yes, more weakly. Same ten models: 1.1% (control), 18.7% (phrase in a clause about somebody else), 36.0% (phrase in the command). | [results](docs/RESULTS_CLAUSE_AND_MINIVLA_20261229_en.md) |
| Is there a default task in another released model? (MiniVLA, LIBERO-90) | Yes, on average: 58.9% of wrong executions go to the default task, 15.9% to each other task of the scene (corrected p = 0.036, four scenes). It ranks first in two of the four scenes. | [results (Chinese)](docs/MINIVLA_RESULTS_C_CHECK_20261230_zh.md) |
| Does paraphrase augmentation help? (own policy, three seeds) | LIBERO-Goal: 31.8% to 41.2%, higher in every seed. LIBERO-Object: 43.4% to 33.1%, lower in every seed. | [results](docs/LIBERO_FOUR_CONDITIONS_SEEDS_20261119.md) |
| Can a language model translate the request first? (Qwen2.5-7B with MiniVLA) | On trained tasks success rises from 62.4% to 82.7%. On new requests a forced choice performs a wrong task in 75.0% of the episodes, so the model must be allowed to answer "none of these". | [results (Chinese)](docs/MINIVLA_RESULTS_C_CHECK_20261230_zh.md) |

**Results that did not support the idea tested** are reported as well. Combining several warning signals before acting is not better than plain text similarity (p = 0.32),
and the rule "the nouns that remain decide whether the default task is performed" is not supported on MiniVLA after correction.

## Policy

![Policy architecture](docs/figures/policy_architecture.png)

Frozen DINOv2 image features and CLIP text features are fused by a cross-attention adapter. A diffusion U-Net then predicts 16 future actions.
The released models VLA-Adapter and MiniVLA are evaluated without further training.

## Where to find things

| Part | Path |
|---|---|
| Policy, training and evaluation of the current study | [`deployment/libero_training_study_v1`](deployment/libero_training_study_v1), [`deployment/libero_training_study_eval_v1`](deployment/libero_training_study_eval_v1) |
| Four augmentation conditions | [`deployment/libero_four_conditions_v1`](deployment/libero_four_conditions_v1), [`deployment/libero_four_conditions_eval_v1`](deployment/libero_four_conditions_eval_v1) |
| Phrase and clause tests | [`deployment/libero_phrase_test_v2`](deployment/libero_phrase_test_v2), [`deployment/libero_clause_test_v1`](deployment/libero_clause_test_v1) |
| Evaluation of VLA-Adapter and MiniVLA | [`deployment/vla_adapter_para_v1`](deployment/vla_adapter_para_v1), [`deployment/minivla_test_v1`](deployment/minivla_test_v1) |
| Checks and translation before acting | [`tools/check_before_acting_20261227`](tools/check_before_acting_20261227) |
| Analysis programs | [`tools`](tools) |
| Per-episode results | [`reports`](reports) |

Each package in `deployment/` has its own instructions (mostly in Chinese) and, in most cases, a list of checksums.
Model weights, datasets, videos and files over 1 MB are not included, so the repository is a record of the code and results rather than a one-command demo.

## Protocols written before the results

For the main tests, the hypotheses, the analysis and the predictions were written down before the runs:
[phrase test](docs/PHRASE_TEST_PROTOCOL_20261225_en.md) ·
[clause test](docs/CLAUSE_TEST_PROTOCOL_20261227_en.md) ·
[MiniVLA](docs/SECOND_SETTING_PROTOCOL_V3_20261227_en.md) ·
[training study](docs/TRAINING_STUDY_PROTOCOL_20261225_en.md) and its [revision](docs/TRAINING_STUDY_REVISION_20261227_en.md) ·
[object test](docs/OBJECT_TEST_PROTOCOL_20261229_en.md)

## Status (30 December 2026)

- **Finished:** the results in the table above.
- **Running:** evaluation of the training study (which training wordings, and how many demonstrations, create a default task) and the object test on MiniVLA.
- **Limits:** simulation only; the success rates of the own policy are moderate and vary strongly between seeds; several effects were measured in one scene.

Earlier work (September to November 2026: Bridge, Push-T and VIOLA experiments) is kept in `reports/`, `docs/` and `cluster_packages/`.
The previous front page with its status notes is in [docs/archive/README_HISTORY_20261227.md](docs/archive/README_HISTORY_20261227.md).
