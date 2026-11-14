#!/usr/bin/env bash
# 用法：bash submit_once.sh <dataset>   dataset 是 bridge / fractal / bc_z / language_table / fanuc 之一
set -euo pipefail
DATASET="${1:?dataset required}"
case "$DATASET" in bridge|fractal|bc_z|language_table|fanuc) ;; *) echo "Unknown dataset $DATASET"; exit 1;; esac
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/separate_fit_v1"
exec 9>".submit-$DATASET.lock"
flock -n 9 || { echo 'Submission in progress'; exit 1; }
[[ ! -e "job_id_$DATASET.txt" ]] || { echo "Already recorded: $(cat "job_id_$DATASET.txt")"; exit 1; }
sha256sum -c SHA256SUMS
(cd "data/$DATASET" && sha256sum -c SHA256SUMS)
"$PROJECT/bin/python" -B train.py --dataset "$DATASET" --root "$ROOT" --check-only
mkdir -p "$ROOT/logs"
printf '%s\n' 'SUBMITTING: preserve marker and inspect scheduler before any retry' > "job_id_$DATASET.txt"
JOB=$(sbatch --parsable --job-name="$DATASET" job.sh "$DATASET")
JOB="${JOB%%;*}"
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo 'Ambiguous response; preserve marker'; exit 1; }
printf '%s\n' "$JOB" > "job_id_$DATASET.txt"
echo "SEPARATE FIT $DATASET: $JOB"
