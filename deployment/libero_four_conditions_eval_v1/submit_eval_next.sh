#!/usr/bin/env bash
# 提交评测作业：只提交"对应的训练已经全部完成"、还没评测完、也不在排队里的组，把排队补满到集群上限（每人最多 5 个作业，训练和评测一起算）。
# 训练优先：请先运行训练的 submit_next.sh，再运行这个。
# 用法：bash submit_eval_next.sh        需要时多次运行（例如每天一次），直到显示全部完成。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
LIMIT=5
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
cd "$ROOT/libero_four_conditions_eval_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
sha256sum -c --quiet SHA256SUMS
if [[ ! -e .checked ]]; then
  "$PY" -B evaluate_four_conditions.py --chunk 0 --runs-root "$ROOT/runs/libero-4cond-v1" --output-root /tmp --check-only
  touch .checked
fi
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 190 ]] || { echo 'Less than 10 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$ROOT/runs/libero-4cond-v1-eval"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B - "$ROOT/runs/libero-4cond-v1" "$ROOT/runs/libero-4cond-v1-eval" <<'PY'
import json, sys
from pathlib import Path
train, ev = Path(sys.argv[1]), Path(sys.argv[2])
def ok(p, key):
    return p.is_file() and bool(json.loads(p.read_text()).get(key))
for c in json.load(open('eval_chunks.json'))['chunks']:
    trained = sum(ok(train / n / 'report.json', 'execution_complete') for n in c['names'])
    evaluated = sum(ok(ev / n / 'summary.json', 'complete') for n in c['names'])
    print(c['index'], trained, evaluated, len(c['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; NOTREADY=0; WAITING=0
while read -r K TRAINED EVALUATED TOTAL; do
  if [[ "$EVALUATED" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "l4e-c$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$TRAINED" -lt "$TOTAL" ]]; then NOTREADY=$((NOTREADY + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable --job-name="l4e-c$K" --output="$ROOT/logs/libero-4cond-eval-c$K-%j.out" job_eval.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted_eval.tsv
    echo "Submitted eval chunk $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Eval chunks: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING ready but no free slot, $NOTREADY training not finished (of 21)"
if [[ "$COMPLETE" -eq 21 ]]; then echo 'ALL 21 EVAL CHUNKS (48 RUNS) COMPLETE'; fi
