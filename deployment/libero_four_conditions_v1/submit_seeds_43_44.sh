#!/usr/bin/env bash
# 老师第九封邮件（2026-11-17）：Spatial / Object / Goal 补跑种子 43、44；LIBERO-10 只保留种子 42。
# 只提交这 6 个块：11 12 13（种子 43）和 18 19 20（种子 44）。LIBERO-10 的块 7-10、14-17 不提交。
# 和 submit_next.sh 一样：把排队补满到 5 个；已完成的跳过；在排队的跳过；超时或失败的会重新提交（自动续训）。
# 用法：bash submit_seeds_43_44.sh     每天运行一次，直到显示 6 个都完成。
# 注意：以后不要再运行 submit_next.sh（它会提交 LIBERO-10 的种子 43/44）。
set -euo pipefail
ROOT=/projects/Zeroshot
PROJECT="$ROOT/envs/multitask-preflight-v1"
LIMIT=5
WANTED="11 12 13 18 19 20"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/libero_four_conditions_v1"
exec 9>.submit.lock
flock -n 9 || { echo 'Another submission is in progress'; exit 1; }
sha256sum -c --quiet SHA256SUMS
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB"
[[ "$USED" -lt 185 ]] || { echo 'Less than 15 GB left in the project folder; not submitting'; exit 1; }
mkdir -p "$ROOT/logs" "$ROOT/runs/libero-4cond-v1"
QUEUED=$(squeue -h -u "$USER" -o '%j')
INQ=$(printf '%s\n' "$QUEUED" | grep -c . || true)
SLOTS=$((LIMIT - INQ))
STATUS=$("$PROJECT/bin/python" -B - "$ROOT/runs/libero-4cond-v1" $WANTED <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1]); wanted = {int(k) for k in sys.argv[2:]}
for c in json.load(open('chunks.json'))['chunks']:
    if c['index'] not in wanted:
        continue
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
echo "Seed 43/44 chunks: $COMPLETE complete, $RUNNING already queued or running, $SUBMITTED submitted now, $WAITING still waiting (of 6)"
if [[ "$COMPLETE" -eq 6 ]]; then echo 'ALL 6 SEED 43/44 CHUNKS (24 RUNS) COMPLETE'; fi
