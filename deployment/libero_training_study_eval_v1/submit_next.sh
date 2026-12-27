#!/usr/bin/env bash
# 提交训练研究的评测。第 K 组评测第 K 个训练作业的模型（第 5-7 组另外包括旧的不增强模型）；训练没完成的组会先跳过。每人最多 5 个作业。
#   bash submit_next.sh                      第一阶段（8 组）
#   bash submit_next.sh wording2 | stove2    第二阶段，对应的训练完成后才用
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-training-study-v1-eval"
LIMIT=5
STAGE="${1:-stage1}"
[[ "$STAGE" == stage1 || "$STAGE" == wording2 || "$STAGE" == stove2 ]] || { echo 'Usage: bash submit_next.sh [stage1|wording2|stove2]'; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_training_study_eval_v1"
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
STATUS=$("$PY" -B - "$ROOT/runs" "$OUT" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
train, ev = Path(sys.argv[1]), Path(sys.argv[2])
def ok(p, key):
    return p.is_file() and bool(json.loads(p.read_text(encoding='utf-8')).get(key))
for g in json.load(open('groups.json', encoding='utf-8'))['groups']:
    if g['stage'] != sys.argv[3]:
        continue
    print(g['index'], sum(ok(train / ('libero-4cond-v1' if n.startswith('libero_goal_none_') else 'libero-training-study-v1') / n / 'report.json', 'execution_complete') for n in g['names']),
          sum(ok(ev / n / 'summary.json', 'complete') for n in g['names']), len(g['names']))
PY
)
TOTAL_GROUPS=0; ALL_MODELS=0; SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0; NOTREADY=0; MODELS=0
while read -r K TRAINED DONE TOTAL; do
  MODELS=$((MODELS + DONE)); ALL_MODELS=$((ALL_MODELS + TOTAL)); TOTAL_GROUPS=$((TOTAL_GROUPS + 1))
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "ltev-g$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$TRAINED" -lt "$TOTAL" ]]; then NOTREADY=$((NOTREADY + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="ltev-g$K" --output="$ROOT/logs/training-study-eval-g$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted group $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Models evaluated: $MODELS of $ALL_MODELS"
echo "Groups: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING ready but no free slot, $NOTREADY training not finished (of $TOTAL_GROUPS)"
if [[ "$COMPLETE" -eq "$TOTAL_GROUPS" ]]; then echo "ALL EVALUATIONS COMPLETE ($STAGE): $OUT/results.md"; fi
