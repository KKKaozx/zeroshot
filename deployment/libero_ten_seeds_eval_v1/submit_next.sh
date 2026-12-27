#!/usr/bin/env bash
# 提交十个种子的评测：只提交"两个模型都训练完"、还没评测完、也不在排队里的组，把排队补满到上限（每人最多 5 个作业，训练和评测一起算）。
# 训练优先：先运行训练的 submit_next.sh，再运行这个。用法：bash submit_next.sh   每天运行一次，直到显示 ALL 20 GROUPS COMPLETE。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-ten-seeds-eval-v1"
LIMIT=5
TOTAL_GROUPS=20
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_ten_seeds_eval_v1"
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
  if printf '%s\n' "$QUEUED" | grep -qx "l10e-g$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$TRAINED" -lt "$TOTAL" ]]; then NOTREADY=$((NOTREADY + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="l10e-g$K" --output="$ROOT/logs/ten-seeds-eval-g$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted group $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Models evaluated: $MODELS of 40"
echo "Groups: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING ready but no free slot, $NOTREADY training not finished (of $TOTAL_GROUPS)"
if [[ "$COMPLETE" -eq "$TOTAL_GROUPS" ]]; then echo "ALL 20 GROUPS COMPLETE: $OUT/results.md"; fi
