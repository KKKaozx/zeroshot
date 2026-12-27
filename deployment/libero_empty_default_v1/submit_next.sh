#!/usr/bin/env bash
# 提交空指令评测，共 4 组。每人最多 5 个作业；这个排在十个种子评测的前面，所以先运行这个，再运行那个。
# 用法：bash submit_next.sh   需要时多次运行，直到显示 ALL 4 GROUPS COMPLETE。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-empty-default-v1"
LIMIT=5
TOTAL_GROUPS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_empty_default_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
[[ -e .checked ]] || { echo 'Please run first: bash check.sh  (must show CHECK OK)'; exit 1; }
sha256sum -c --quiet SHA256SUMS
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 190 ]] || { echo 'Less than 10 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$OUT"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B - "$ROOT/runs/libero-4cond-v1" "$OUT" <<'PY'
import json, sys
from pathlib import Path
train, ev = Path(sys.argv[1]), Path(sys.argv[2])
def ok(p, key):
    return p.is_file() and bool(json.loads(p.read_text(encoding='utf-8')).get(key))
for g in json.load(open('groups.json', encoding='utf-8'))['groups']:
    print(g['index'], sum(ok(train / n / 'report.json', 'execution_complete') for n in g['names']),
          sum(ok(ev / n / 'summary.json', 'complete') for n in g['names']), len(g['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0; NOTREADY=0; MODELS=0
while read -r K TRAINED DONE TOTAL; do
  MODELS=$((MODELS + DONE))
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "emp-g$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$TRAINED" -lt "$TOTAL" ]]; then NOTREADY=$((NOTREADY + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="emp-g$K" --output="$ROOT/logs/empty-default-g$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted group $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Models evaluated: $MODELS of 26"
echo "Groups: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING ready but no free slot, $NOTREADY training not finished (of $TOTAL_GROUPS)"
if [[ "$COMPLETE" -eq "$TOTAL_GROUPS" ]]; then echo "ALL 4 GROUPS COMPLETE: $OUT/results.md"; fi
