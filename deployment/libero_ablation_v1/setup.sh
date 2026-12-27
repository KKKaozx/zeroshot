#!/usr/bin/env bash
# 第一次使用前在登录节点运行：链接集群上已有的训练数据（不复制），检查所有文件。看到 CHECK OK 再运行 submit_next.sh。
set -euo pipefail
ROOT=/projects/Zeroshot
TRAIN_ENV="$ROOT/envs/multitask-preflight-v1"
EVAL_PY="$ROOT/envs/libero-eval-v1/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
cd "$ROOT/libero_ablation_v1"
for S in libero_spatial libero_object libero_goal; do
  F="$ROOT/libero_four_conditions_v1/inputs_$S.npz"
  [[ -f "$F" ]] || { echo "MISSING $F  (the old training data is needed)"; exit 1; }
  [[ -e "inputs_$S.npz" ]] || ln -s "$F" "inputs_$S.npz"
done
echo 'Checking files (a few minutes)...'
sha256sum -c --quiet SHA256SUMS && echo 'package files OK'
for K in 0 3 4; do   # 三个套件各一组，其中两组用 CLIP 图像编码器
  LD_LIBRARY_PATH="$TRAIN_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$TRAIN_ENV/bin/python" -B train_ablation.py --root "$ROOT" --chunk "$K" --check-only >/dev/null
done
echo 'training check OK'
"$EVAL_PY" -B evaluate_ablation.py --names check --runs-root /tmp --output-root /tmp --check-only >/dev/null
echo 'evaluation check OK'
"$EVAL_PY" -B list_chunks.py old "$ROOT/runs/libero-4cond-v1-eval"
touch .checked
echo 'CHECK OK'
