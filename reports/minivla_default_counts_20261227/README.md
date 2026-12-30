Demonstrations and frames per LIBERO-90 task, counted from F:/LIBERO/libero_90 (original data; 90 x 50 = 4,500 demos, 669,043 frames). Exploratory: the MiniVLA defaults were already known.
Each entry in demos_libero90.json: [demonstrations, frames, steps with near-zero arm action].
The released MiniVLA was trained on 3,924 trajectories / 569,230 transitions (dataset_statistics.json), so its per-task counts are not known.

Added 2026-12-27 (22nd email): the data used for the released MiniVLA is not published. count_public_version.py counts a similar public version made with the OpenVLA script (jesbu1/libero_90_*, 3,959 demos / 574,571 steps against 3,924 / 569,230). Results: public_version_counts.json; summary in docs/TEACHER_EMAIL22_TASKS_20261227_zh.md. It is not the data MiniVLA saw.
