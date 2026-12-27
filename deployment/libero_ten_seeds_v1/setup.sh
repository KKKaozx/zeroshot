#!/usr/bin/env bash
# 第一次使用前在登录节点运行：把集群上已有的训练数据链接过来（不复制，不占空间），并检查所有文件。
# 看到 CHECK OK 再运行 submit_next.sh。不用显卡，不训练。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/multitask-preflight-v1/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export LD_LIBRARY_PATH="$ROOT/envs/multitask-preflight-v1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_ten_seeds_v1"
for S in libero_object libero_goal; do
  F="$ROOT/libero_four_conditions_v1/inputs_$S.npz"
  [[ -f "$F" ]] || { echo "MISSING $F  (the old training data is needed)"; exit 1; }
  [[ -e "inputs_$S.npz" ]] || ln -s "$F" "inputs_$S.npz"
done
echo 'Checking files (about 1-2 minutes)...'
sha256sum -c --quiet SHA256SUMS && echo 'package files OK'
for K in 0 1; do   # 每个套件各查一组
  "$PY" -B train_four_conditions.py --root "$ROOT" --chunk "$K" --check-only >/dev/null
done
"$PY" -B - "$ROOT/runs/libero-4cond-v1" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1]); old = 0
for s in ('libero_object', 'libero_goal'):
    for c in ('none', 'paraphrase'):
        for k in (42, 43, 44):
            old += (base / f'{s}_{c}_s{k}' / 'policy_final.pt').is_file()
print(f'old models for seeds 42-44 found: {old}/12')
PY
touch .checked
echo 'CHECK OK'
