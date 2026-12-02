# 集群用户名和地址的替换说明（2026-12-02）

这个仓库是公开的。GitHub main 上 121 个文件里的集群用户名和内网地址已换成 `USER@CLUSTER_HOST` 或 `USER@login-`，其他内容没有改。

- 只改了 GitHub main。本地原件和已上传到集群的包没有改。
- 旧的提交历史里仍然能查到原文。
- 下面 25 个文件的 SHA256 记录在别的文件里。那些记录对应替换前的原件，没有改动，所以在 GitHub 版本上校验这些文件会不通过。需要校验时请用本地原件，或替换前的提交 `13339a5f4c6ce9773540225d72399262a068f073`。

| 被替换的文件 | 记录它哈希的文件 |
|---|---|
| `deployment/bridge_command8_fresh_scaled_v1/README.md` | `deployment/bridge_command8_fresh_scaled_v1/SHA256SUMS` |
| `deployment/bridge_command8_source_v1/README.md` | `deployment/bridge_command8_source_v1/SHA256SUMS` |
| `deployment/bridge_timestep_repair_v1/README.md` | `deployment/bridge_timestep_repair_v1/SHA256SUMS` |
| `deployment/bridge_timestep_repair_v1r1/README.md` | `deployment/bridge_timestep_repair_v1r1/SHA256SUMS` |
| `deployment/dino_gripper_sidecar_v1/README.md` | `deployment/dino_gripper_sidecar_v1/SHA256SUMS` |
| `deployment/episode_relative_pose_pair_v1/README.md` | `deployment/episode_relative_pose_pair_v1/SHA256SUMS` |
| `deployment/episode_relative_pose_pair_v2/README.md` | `deployment/episode_relative_pose_pair_v2/SHA256SUMS`, `deployment/episode_relative_pose_pair_v2r1/SHA256SUMS` |
| `deployment/episode_relative_pose_pair_v2r1/README.md` | `cluster_packages/episode_relative_pose_pair_v2r1_runtime_fix/SHA256SUMS` |
| `deployment/gripper_event_repair_v1/README.md` | `deployment/gripper_event_repair_v1/SHA256SUMS` |
| `deployment/libero_four_conditions_eval_v1/README.md` | `deployment/libero_four_conditions_eval_v1/SHA256SUMS` |
| `deployment/libero_native_grasp_v1/README.md` | `deployment/libero_native_grasp_v1/SHA256SUMS` |
| `deployment/libero_native_supervised_v1/README.md` | `deployment/libero_native_supervised_v1/SHA256SUMS` |
| `deployment/libero_suite_pilot_v1/README.md` | `deployment/libero_suite_pilot_v1/SHA256SUMS` |
| `deployment/oxe_current_pose_preflight_v1/README.md` | `deployment/oxe_current_pose_formal_v1/formal_contract.json`, `deployment/oxe_current_pose_preflight_v1/SHA256SUMS` |
| `deployment/oxe_target_pair_eval_repair_v1/README.md` | `deployment/oxe_target_pair_eval_repair_v1/SHA256SUMS` |
| `deployment/oxe_target_pair_short_v1/README.md` | `deployment/oxe_current_pose_preflight_v1/protocol.json`, `deployment/oxe_target_pair_eval_repair_v1/repair_contract.json`, `deployment/oxe_target_pair_short_v1/SHA256SUMS`, `deployment/oxe_target_pair_short_v1/pair_protocol.json` |
| `deployment/separate_fit_v1/README.md` | `deployment/separate_fit_v1/SHA256SUMS` |
| `deployment/viola_native_v1/README.md` | `deployment/viola_native_v1/SHA256SUMS` |
| `reports/bridge_backbone_pair_a40_229116/user_terminal.txt` | `reports/bridge_backbone_pair_a40_229116/analysis.json` |
| `reports/gripper_event_repair_236140/user_terminal.txt` | `reports/gripper_event_repair_236140/audit.json` |
| `scripts/cluster/bridge_ema_pair_v1/README.md` | `reports/bridge_ema_pair_preparation_20261009.json` |
| `scripts/cluster/bridge_input_origin_v1/README.md` | `reports/bridge_input_origin_preparation_20261010.json` |
| `scripts/cluster/bridge_scheduler_compare_v1/README.md` | `reports/bridge_scheduler_comparison_preparation_20261010.json` |
| `scripts/cluster/bridge_xyz_stats_v1/README.md` | `reports/bridge_xyz_stats_preparation_20261010.json` |
| `scripts/download_bridge_pair_229116_reports.ps1` | `reports/prediction_target_reuse_review_20261028/report.json` |
