#!/usr/bin/env bash
# 登录节点上的 CPU 检查（不仿真、不用显卡）。看到 CHECK OK 再运行 submit_next.sh。
set -euo pipefail
ROOT=/projects/Zeroshot
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
cd "$ROOT/libero_nonsense_default_v1"
sha256sum -c --quiet SHA256SUMS && echo "package files OK"
"$ROOT/envs/libero-eval-v1/bin/python" -B evaluate_nonsense.py --runs-root "$ROOT/runs/libero-4cond-v1" --output-root /tmp --check-only
touch .checked
