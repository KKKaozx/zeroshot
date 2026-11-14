#!/usr/bin/env bash
#SBATCH --job-name=libero-suite-pilot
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
#SBATCH --output=/projects/Zeroshot/logs/libero-suite-pilot-%j.out
# 用法：sbatch job.sh            新的训练，输出 runs/libero-suite-pilot-<JOB>
#       sbatch job.sh <旧JOB号>  从 runs/libero-suite-pilot-<旧JOB号>/latest.pt 续训
set -euo pipefail
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_suite_pilot_v1"
sha256sum -c --quiet SHA256SUMS
if [[ $# -ge 1 ]]; then
  ARGS=(--output "$ROOT/runs/libero-suite-pilot-$1" --resume)
else
  ARGS=(--output "$ROOT/runs/libero-suite-pilot-${SLURM_JOB_ID}")
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
CHILD=
stop_child() { if [[ -n "$CHILD" ]]; then kill -USR1 "$CHILD" || true; fi; }
trap stop_child USR1 TERM
"$PROJECT/bin/python" -B -u train_suite.py --root "$ROOT" "${ARGS[@]}" &
CHILD=$!
set +e
wait "$CHILD"
STATUS=$?
if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; STATUS=$?; fi
exit "$STATUS"
