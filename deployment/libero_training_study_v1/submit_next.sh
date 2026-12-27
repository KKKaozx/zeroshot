#!/usr/bin/env bash
# 提交训练研究。只提交还没完成、也不在排队里的作业，把排队补满到上限（每人最多 5 个，和其他实验一起算）。超时的会自动续训。
#   bash submit_next.sh            第一阶段（措辞研究种子 42-46，碗条件十个种子；共 8 个作业）
#   bash submit_next.sh wording2   措辞研究第二步（种子 47-51），只有方案里写好的条件满足时才用
#   bash submit_next.sh stove2     碗条件第二阶段（多练开炉子），只有第一阶段的主要检验成立时才用
# 默认避开节点 gpu-a40-1（2026-12-20 有 3 个作业在那里一启动就失败）。可以用时：EXCLUDE= bash submit_next.sh
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/multitask-preflight-v1/bin/python"
RUNS="$ROOT/runs/libero-training-study-v1"
STAGE="${1:-stage1}"
LIMIT=5
EXCLUDE="${EXCLUDE-gpu-a40-1}"
[[ "$STAGE" == stage1 || "$STAGE" == wording2 || "$STAGE" == stove2 ]] || { echo 'Usage: bash submit_next.sh [stage1|wording2|stove2]'; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$ROOT/envs/multitask-preflight-v1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$ROOT/libero_training_study_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
[[ -e .checked ]] || { echo 'Please run first: bash setup.sh  (must show CHECK OK)'; exit 1; }
sha256sum -c --quiet SHA256SUMS
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 170 ]] || { echo 'Less than 30 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$RUNS"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B - "$RUNS" "$STAGE" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
for c in json.load(open('chunks.json', encoding='utf-8'))['chunks']:
    if c['stage'] != sys.argv[2]:
        continue
    done = 0
    for name in c['names']:
        r = base / name / 'report.json'
        done += r.is_file() and bool(json.loads(r.read_text(encoding='utf-8')).get('execution_complete'))
    print(c['index'], done, len(c['names']))
PY
)
SUBMITTED=0; COMPLETE=0; RUNNING=0; WAITING=0; DONE_RUNS=0; ALL_RUNS=0; JOBS=0
while read -r K DONE TOTAL; do
  JOBS=$((JOBS + 1)); DONE_RUNS=$((DONE_RUNS + DONE)); ALL_RUNS=$((ALL_RUNS + TOTAL))
  if [[ "$DONE" -eq "$TOTAL" ]]; then COMPLETE=$((COMPLETE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "ltrn-c$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable ${EXCLUDE:+--exclude="$EXCLUDE"} --job-name="ltrn-c$K" --output="$ROOT/logs/training-study-c$K-%j.out" job.sh "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\n' "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted group $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Trainings finished: $DONE_RUNS of $ALL_RUNS"
echo "Jobs: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING waiting for a free slot (of $JOBS)"
if [[ "$COMPLETE" -eq "$JOBS" ]]; then echo "ALL TRAININGS COMPLETE ($STAGE)"; fi
