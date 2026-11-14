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
# 由 submit_eval_next.sh 提交：sbatch --job-name=l4e-c<K> --output=... job_eval.sh <K>
# 一个作业 = eval_chunks.json 里的第 K 组（和训练第 K 组是同一批模型）。输出：runs/libero-4cond-v1-eval/<运行名>/
# 已完成的任务自动跳过；10 小时后不再开始新任务。所以超时后重新提交同一个 K 即可接着评测。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR="$ROOT/runs/libero-4cond-v1-eval/_cache/matplotlib" NUMBA_CACHE_DIR="$ROOT/runs/libero-4cond-v1-eval/_cache/numba"
cd "$ROOT/libero_four_conditions_eval_v1"
sha256sum -c --quiet SHA256SUMS
K="$1"
[[ "$K" =~ ^[0-9]+$ ]] || { echo "Chunk index required"; exit 1; }
mkdir -p "$ROOT/runs/libero-4cond-v1-eval/_cache"
echo "EVAL CHUNK $K  job ${SLURM_JOB_ID}  node $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
CHILD=
stop_child() { if [[ -n "$CHILD" ]]; then kill -USR1 "$CHILD" || true; fi; }
trap stop_child USR1 TERM
"$PY" -B -u evaluate_four_conditions.py --chunk "$K" --runs-root "$ROOT/runs/libero-4cond-v1" \
  --output-root "$ROOT/runs/libero-4cond-v1-eval" --parallel 20 --max-seconds 36000 &
CHILD=$!
set +e
wait "$CHILD"
STATUS=$?
if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; STATUS=$?; fi
exit "$STATUS"
