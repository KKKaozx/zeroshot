#!/usr/bin/env bash
# 第一次使用前在登录节点运行：链接集群上已有的训练数据（不复制，不占空间），检查所有文件。不用显卡，不训练。
# 看到 CHECK OK 再运行 submit_next.sh。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/multitask-preflight-v1/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export LD_LIBRARY_PATH="$ROOT/envs/multitask-preflight-v1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_training_study_v1"
F="$ROOT/libero_four_conditions_v1/inputs_libero_goal.npz"
[[ -f "$F" ]] || { echo "MISSING $F  (the old training data is needed)"; exit 1; }
[[ -e inputs_libero_goal.npz ]] || ln -s "$F" inputs_libero_goal.npz
echo 'Checking files (about 1 minute)...'
sha256sum -c --quiet SHA256SUMS && echo 'package files OK'
for K in 0 5; do   # 措辞研究和碗条件各查一组
  "$PY" -B train_study.py --root "$ROOT" --chunk "$K" --check-only >/dev/null
done
echo 'training check OK'
N=0; for K in 42 43 44 45 46 47 48 49 50 51; do [[ -f "$ROOT/runs/libero-4cond-v1/libero_goal_none_s$K/policy_final.pt" ]] && N=$((N + 1)); done
echo "old none models used as the reference: $N/10"
touch .checked
echo 'CHECK OK'
