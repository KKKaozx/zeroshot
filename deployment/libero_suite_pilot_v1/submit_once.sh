#!/usr/bin/env bash
# 只提交一次新的试跑训练；会先在登录节点做 CPU 检查（不用显卡）。
set -euo pipefail
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_suite_pilot_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Submission in progress'; exit 1; }
[[ ! -e job_id.txt ]] || { echo "Already submitted: $(cat job_id.txt)"; exit 1; }
sha256sum -c --quiet SHA256SUMS
"$PROJECT/bin/python" -B train_suite.py --root "$ROOT" --check-only
USED=$(du -sB1G "$ROOT" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 190 ]] || { echo 'Less than 10 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$ROOT/runs"
JOB=$(sbatch --parsable job.sh)
JOB="${JOB%%;*}"
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
printf '%s\n' "$JOB" > job_id.txt
echo "LIBERO SUITE PILOT: $JOB"
