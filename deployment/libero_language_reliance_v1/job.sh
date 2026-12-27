#!/usr/bin/env bash
#SBATCH --partition=cluster02
#SBATCH --account=msc
#SBATCH --qos=msc
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=11:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/projects/Zeroshot
# 由 submit_next.sh 提交：sbatch --job-name=lr-g<K> --output=... job.sh <K>
# 一个作业 = groups.json 第 K 组（一个套件 × 一个种子的"不增强"和"换说法"两个模型）。输出：runs/libero-language-reliance-v1/<运行名>/
# 已完成的任务自动跳过；10 小时后不再开始新任务，超时后重新提交同一个 K 即可接着评测。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-language-reliance-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR="$OUT/_cache/matplotlib" NUMBA_CACHE_DIR="$OUT/_cache/numba"
cd "$ROOT/libero_language_reliance_v1"
sha256sum -c --quiet SHA256SUMS
K="$1"
[[ "$K" =~ ^[0-9]+$ ]] || { echo "Group index required"; exit 1; }
mkdir -p "$OUT/_cache"
echo "LANGUAGE RELIANCE GROUP $K  job ${SLURM_JOB_ID}  node $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
CHILD=
stop_child() { if [[ -n "$CHILD" ]]; then kill -USR1 "$CHILD" || true; fi; }
trap stop_child USR1 TERM
"$PY" -B -u evaluate_language_reliance.py --group "$K" --runs-root "$ROOT/runs/libero-4cond-v1" \
  --output-root "$OUT" --parallel 20 --max-seconds 36000 &
CHILD=$!
set +e
wait "$CHILD"
STATUS=$?
if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; STATUS=$?; fi
set -e
DONE=$(ls "$OUT"/libero_*_s4?/summary.json 2>/dev/null | xargs -r grep -l '"complete": true' | wc -l)
echo "models complete: $DONE / 18"
if [[ "$DONE" -eq 18 ]]; then
  "$PY" -B summarize_reliance.py --ours "$OUT" --original "$ROOT/runs/libero-4cond-v1-eval" > /dev/null && echo "ALL DONE: $OUT/results.md"
fi
exit "$STATUS"
