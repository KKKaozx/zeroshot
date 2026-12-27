#!/usr/bin/env bash
# 登录节点上的 CPU 检查（不仿真、不用显卡）：模型文件、BDDL、初始状态、DINO/CLIP 文件。看到 CHECK OK 再 sbatch job.sh。
set -euo pipefail
ROOT=/projects/Zeroshot
PKG="$ROOT/libero90_to_suites_v1"
cd "$PKG"
sha256sum -c --quiet SHA256SUMS && echo "package files OK"
POLICY="$ROOT/runs/libero-suite-pilot-1733730/policy_60000.pt"
[[ -f "$POLICY" ]] || POLICY="$PKG/policy_60000.pt"
[[ -f "$POLICY" ]] || { echo "MISSING policy_60000.pt: please upload it to $PKG/"; exit 1; }
echo "policy: $POLICY"
"$ROOT/envs/libero-eval-v1/bin/python" -B evaluate_libero90_suites.py --policy "$POLICY" --output-root "$ROOT/runs/libero90-to-suites-v1" --check-only
