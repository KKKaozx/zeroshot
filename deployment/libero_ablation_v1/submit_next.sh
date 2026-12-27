#!/usr/bin/env bash
# 提交消融实验：训练完的组先评测，再训练新的组；只提交还没完成、也不在排队里的，把排队补满到上限（每人最多 5 个作业，和其他实验一起算）。
# 十个种子的训练优先：先运行那边的 submit_next.sh，再运行这个。每天一次，直到显示 ALL ABLATIONS COMPLETE。
# 默认避开节点 gpu-a40-1（2026-12-20 有 3 个作业在那里一启动就失败）。节点修好后可以用：EXCLUDE= bash submit_next.sh
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
RUNS="$ROOT/runs/libero-ablation-v1"
OUT="$ROOT/runs/libero-ablation-v1-eval"
LIMIT=5
EXCLUDE="${EXCLUDE-gpu-a40-1}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_ablation_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
[[ -e .checked ]] || { echo 'Please run first: bash setup.sh  (must show CHECK OK)'; exit 1; }
sha256sum -c --quiet SHA256SUMS
USED=$(du -sB1G "$ROOT/" | cut -f1)
echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 170 ]] || { echo 'Less than 30 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$RUNS" "$OUT"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PY" -B list_chunks.py status "$RUNS" "$OUT")
DONE=0; RUNNING=0; SUBMITTED=0; WAITING=0; NOTREADY=0; TOTAL=0
while read -r STAGE K STATE; do
  TOTAL=$((TOTAL + 1))
  if [[ "$STATE" == done ]]; then DONE=$((DONE + 1)); continue; fi
  if printf '%s\n' "$QUEUED" | grep -qx "labl-$STAGE$K"; then RUNNING=$((RUNNING + 1)); continue; fi
  if [[ "$STATE" == notready ]]; then NOTREADY=$((NOTREADY + 1)); continue; fi
  if [[ "$SLOTS" -gt 0 ]]; then
    JOB=$(sbatch --parsable ${EXCLUDE:+--exclude="$EXCLUDE"} --job-name="labl-$STAGE$K" --output="$ROOT/logs/ablation-$STAGE$K-%j.out" job.sh "$STAGE" "$K")
    JOB="${JOB%%;*}"
    [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $JOB"; exit 1; }
    printf '%s\t%s\t%s\t%s\n' "$STAGE" "$K" "$JOB" "$(date '+%F %T')" >> submitted.tsv
    echo "Submitted $STAGE $K as job $JOB"
    SLOTS=$((SLOTS - 1)); SUBMITTED=$((SUBMITTED + 1))
  else
    WAITING=$((WAITING + 1))
  fi
done <<< "$STATUS"
echo "Jobs: $DONE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING waiting for a free slot, $NOTREADY evaluations waiting for training (of $TOTAL)"
if [[ "$DONE" -eq "$TOTAL" ]]; then echo "ALL ABLATIONS COMPLETE: $OUT/results.md"; fi
