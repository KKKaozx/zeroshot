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
# 由 submit_next.sh 提交：job.sh train K（训练 chunks.json 第 K 组）或 job.sh eval K（评测第 K 组，两个进程同时跑）。
# 已完成的自动跳过；超时或失败后重新提交同一组会接着做。
set -euo pipefail
ROOT=/projects/Zeroshot
STAGE="$1"
K="$2"
RUNS="$ROOT/runs/libero-ablation-v1"
OUT="$ROOT/runs/libero-ablation-v1-eval"
[[ "$K" =~ ^[0-9]+$ ]] || { echo "Usage: job.sh train|eval K"; exit 1; }
[[ "$STAGE" == train || "$STAGE" == eval ]] || { echo "Usage: job.sh train|eval K"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
cd "$ROOT/libero_ablation_v1"
sha256sum -c --quiet SHA256SUMS
mkdir -p "$RUNS" "$OUT/_cache"
echo "ABLATION $STAGE $K  job ${SLURM_JOB_ID}  node $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
PIDS=()
forward() { for P in "${PIDS[@]}"; do kill -USR1 "$P" 2>/dev/null || true; done; }
trap forward USR1 TERM
if [[ "$STAGE" == train ]]; then
  PROJECT="$ROOT/envs/multitask-preflight-v1"
  export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
  "$PROJECT/bin/python" -B -u train_ablation.py --root "$ROOT" --chunk "$K" --output-root "$RUNS" &
  PIDS+=($!)
else
  PY="$ROOT/envs/libero-eval-v1/bin/python"
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  for I in 0 1; do
    NAMES=$("$PY" -B list_chunks.py eval-names "$K" "$I")
    echo "process $I: $NAMES"
    MPLCONFIGDIR="$OUT/_cache/mpl-$K-$I" NUMBA_CACHE_DIR="$OUT/_cache/numba-$K-$I" \
      "$PY" -B -u evaluate_ablation.py --names $NAMES --runs-root "$RUNS" --output-root "$OUT" --parallel 20 --max-seconds 36000 &
    PIDS+=($!)
  done
fi
STATUS=0
set +e
for P in "${PIDS[@]}"; do
  wait "$P"; S=$?
  while kill -0 "$P" 2>/dev/null; do wait "$P"; S=$?; done   # 信号会打断 wait，继续等子进程保存完
  [[ "$S" -eq 0 ]] || STATUS=$S
done
if [[ "$STAGE" == eval ]]; then
  "$PY" -B summarize_ablation.py --eval-root "$OUT" --train-root "$RUNS" --old-root "$ROOT/runs/libero-4cond-v1-eval" > /dev/null && echo "updated $OUT/results.md"
fi
exit "$STATUS"
