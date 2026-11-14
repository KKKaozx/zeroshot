#!/usr/bin/env bash
# 把排队补满到集群上限（每人最多 5 个作业），按 chunks.json 的顺序提交还没完成、也不在排队里的作业。
# 已完成的跳过；在排队或运行的跳过；上次超时或失败的会重新提交（自动续训）。
# 用法：bash submit_next.sh        需要时多次运行（例如每天一次），直到显示全部完成。
set -euo pipefail
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
LIMIT=5
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export LD_LIBRARY_PATH="$PROJECT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_four_conditions_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
sha256sum -c --quiet SHA256SUMS
if [[ ! -e .checked ]]; then
  for K in 0 4 5 6; do
    "$PROJECT/bin/python" -B train_four_conditions.py --root "$ROOT" --chunk "$K" --check-only
  done
  touch .checked
fi
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 185 ]] || { echo 'Less than 15 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$ROOT/runs/libero-4cond-v1"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PROJECT/bin/python" -B - "$ROOT/runs/libero-4cond-v1" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
for c in json.load(open('chunks.json'))['chunks']:
    done = 0
    for name in c['names']:
        r = base / name / 'report.json'
        if r.is_file() and json.loads(r.read_text()).get('execution_complete'):
            done += 1
    print(c['index'], done, len(c['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0
while read -r K DONE TOTAL; do
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "l4c-c$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="l4c-c$K" --output="$ROOT/logs/libero-4cond-c$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted chunk $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Chunks: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING still waiting (of 21)"
if [[ "$COMPLETE" -eq 21 ]]; then echo 'ALL 21 CHUNKS (48 RUNS) COMPLETE'; fi
