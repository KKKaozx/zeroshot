#!/usr/bin/env bash
#SBATCH --partition=cluster02
#SBATCH --account=msc
#SBATCH --qos=msc
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=11:00:00
#SBATCH --no-requeue
#SBATCH --job-name=l90-suites
#SBATCH --output=/projects/Zeroshot/logs/libero90-to-suites-%j.out
#SBATCH --chdir=/projects/Zeroshot
# LIBERO-90 预实验模型（1733730，60k）在 Spatial/Object/Goal 上零样本评测，每套件 500 个回合。
# 已完成的任务自动跳过；10 小时后不再开始新任务。超时后再 sbatch 一次即可接着跑。
# 全部完成后自动生成 runs/libero90-to-suites-v1/results.md（和 VIOLA、四条件"不增强"模型对比）。
set -euo pipefail
ROOT=/projects/Zeroshot
PKG="$ROOT/libero90_to_suites_v1"
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero90-to-suites-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p "$OUT/_cache"
export MPLCONFIGDIR="$OUT/_cache/matplotlib" NUMBA_CACHE_DIR="$OUT/_cache/numba"
cd "$PKG"
sha256sum -c --quiet SHA256SUMS
POLICY="$ROOT/runs/libero-suite-pilot-1733730/policy_60000.pt"
[[ -f "$POLICY" ]] || POLICY="$PKG/policy_60000.pt"
echo "LIBERO90 TO SUITES  job ${SLURM_JOB_ID:-none}  node $(hostname)  policy $POLICY"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"$PY" -B -u evaluate_libero90_suites.py --policy "$POLICY" --output-root "$OUT" --parallel 20 --max-seconds 36000
DONE=$(ls "$OUT"/libero_{spatial,object,goal}/task_*.json 2>/dev/null | wc -l)
echo "TASK FILES $DONE/30"
if [[ "$DONE" -eq 30 ]]; then
  "$PY" -B summarize_transfer.py --ours "$OUT" --within "$ROOT/runs/libero-4cond-v1-eval"
  echo "ALL DONE: $OUT/results.md"
fi
