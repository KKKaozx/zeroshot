#!/usr/bin/env bash
# 提交十个种子的训练：只提交还没完成、也不在排队里的组，把排队补满到上限（每人最多 5 个作业）。
# 超时或失败的会重新提交，并自动续训。用法：bash submit_next.sh   每天运行一次，直到显示 ALL 8 CHUNKS COMPLETE。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/multitask-preflight-v1/bin/python"
LIMIT=5
TOTAL_CHUNKS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_ten_seeds_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
[[ -e .checked ]] || { echo 'Please run first: bash setup.sh  (must show CHECK OK)'; exit 1; }
sha256sum -c --quiet SHA256SUMS
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 180 ]] || { echo 'Less than 20 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$ROOT/runs/libero-4cond-v1"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B - "$ROOT/runs/libero-4cond-v1" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
for c in json.load(open('chunks.json', encoding='utf-8'))['chunks']:
    done = 0
    for name in c['names']:
        r = base / name / 'report.json'
        done += r.is_file() and bool(json.loads(r.read_text(encoding='utf-8')).get('execution_complete'))
    print(c['index'], done, len(c['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0; RUNS=0
while read -r K DONE TOTAL; do
  RUNS=$((RUNS + DONE))
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "l10s-c$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="l10s-c$K" --output="$ROOT/logs/ten-seeds-c$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted chunk $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Runs finished: $RUNS of 28"
echo "Chunks: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING waiting for a free slot (of $TOTAL_CHUNKS)"
if [[ "$COMPLETE" -eq "$TOTAL_CHUNKS" ]]; then echo 'ALL 8 CHUNKS COMPLETE'; fi
