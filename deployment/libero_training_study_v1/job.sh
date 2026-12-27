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
# 由 submit_next.sh 提交：sbatch --job-name=ltrn-c<K> --output=... job.sh <K>
# 一个作业 = chunks.json 里的第 K 组（几次训练依次跑，画面只编码一次）。输出：runs/libero-training-study-v1/<运行名>/
# 已完成的运行自动跳过；有 latest.pt 的自动续训。所以超时或失败后，重新提交同一个 K 即可。
set -euo pipefail
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_training_study_v1"
sha256sum -c --quiet SHA256SUMS
K="$1"
[[ "$K" =~ ^[0-9]+$ ]] || { echo "Chunk index required"; exit 1; }
mkdir -p "$ROOT/runs/libero-training-study-v1"
echo "CHUNK $K  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
CHILD=
stop_child() { if [[ -n "$CHILD" ]]; then kill -USR1 "$CHILD" || true; fi; }
trap stop_child USR1 TERM
"$PROJECT/bin/python" -B -u train_study.py --root "$ROOT" --chunk "$K" --output-root "$ROOT/runs/libero-training-study-v1" &
CHILD=$!
set +e
wait "$CHILD"
STATUS=$?
if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; STATUS=$?; fi
exit "$STATUS"
