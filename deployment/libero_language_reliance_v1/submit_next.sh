#!/usr/bin/env bash
# 提交语言依赖度评测：只提交还没评测完、也不在排队里的组，把排队补满到上限（每人最多 5 个作业）。
# 用法：bash submit_next.sh        需要时多次运行（例如每天一次），直到显示 ALL 9 GROUPS COMPLETE。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-language-reliance-v1"
LIMIT=5
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
cd "$ROOT/libero_language_reliance_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
sha256sum -c --quiet SHA256SUMS
[[ -e .checked ]] || { echo 'Please run: bash check.sh  (must show CHECK OK first)'; exit 1; }
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 190 ]] || { echo 'Less than 10 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$OUT"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for g in json.load(open('groups.json', encoding='utf-8'))['groups']:
    done = sum((out / n / 'summary.json').is_file() and bool(json.loads((out / n / 'summary.json').read_text()).get('complete')) for n in g['names'])
    print(g['index'], done, len(g['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0
while read -r K DONE TOTAL; do
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "lr-g$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="lr-g$K" --output="$ROOT/logs/language-reliance-g$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted group $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Groups: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING waiting for a free slot (of 9)"
if [[ "$COMPLETE" -eq 9 ]]; then echo 'ALL 9 GROUPS COMPLETE'; fi
