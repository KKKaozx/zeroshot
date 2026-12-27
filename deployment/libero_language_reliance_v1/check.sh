#!/usr/bin/env bash
# 登录节点上的 CPU 检查（不仿真、不用显卡）：包文件、18 个模型、BDDL、初始状态、DINO/CLIP 文件。看到 CHECK OK 再运行 submit_next.sh。
set -euo pipefail
ROOT=/projects/Zeroshot
cd "$ROOT/libero_language_reliance_v1"
sha256sum -c --quiet SHA256SUMS && echo "package files OK"
"$ROOT/envs/libero-eval-v1/bin/python" -B evaluate_language_reliance.py --runs-root "$ROOT/runs/libero-4cond-v1" \
  --output-root /tmp --names x --check-only
touch .checked
