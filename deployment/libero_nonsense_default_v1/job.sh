#!/usr/bin/env bash
#SBATCH --partition=cluster02
#SBATCH --account=msc
#SBATCH --qos=msc
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=11:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/projects/Zeroshot
# 由 submit_next.sh 提交。一个作业 = groups.json 第 K 组，两个进程同时跑，每个进程依次评测 6-7 个模型。
# 已完成的任务自动跳过；10 小时后不再开始新任务，没做完的重新提交即可接着评测。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/libero-eval-v1/bin/python"
OUT="$ROOT/runs/libero-nonsense-default-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd "$ROOT/libero_nonsense_default_v1"
sha256sum -c --quiet SHA256SUMS
K="$1"
[[ "$K" =~ ^[0-9]+$ ]] || { echo "Group index required"; exit 1; }
mapfile -t STREAMS < <("$PY" -B -c "import json,sys; [print(*s) for s in json.load(open('groups.json', encoding='utf-8'))['groups'][int(sys.argv[1])]['streams']]" "$K")
[[ "${#STREAMS[@]}" -eq 2 ]] || { echo "Expected two streams"; exit 1; }
mkdir -p "$OUT/_cache"
echo "NON-INSTRUCTION GROUP $K  job ${SLURM_JOB_ID}  node $(hostname)"; printf '  %s\n' "${STREAMS[@]}"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
PIDS=()
forward() { for P in "${PIDS[@]}"; do kill -USR1 "$P" 2>/dev/null || true; done; }
trap forward USR1 TERM
for I in 0 1; do
  MPLCONFIGDIR="$OUT/_cache/mpl-$K-$I" NUMBA_CACHE_DIR="$OUT/_cache/numba-$K-$I" \
    "$PY" -B -u evaluate_nonsense.py --names ${STREAMS[$I]} --runs-root "$ROOT/runs/libero-4cond-v1" \
    --output-root "$OUT" --parallel 20 --max-seconds 36000 &
  PIDS+=($!)
done
STATUS=0
set +e
for P in "${PIDS[@]}"; do
  wait "$P"; S=$?
  while kill -0 "$P" 2>/dev/null; do wait "$P"; S=$?; done   # 收到信号会打断 wait，继续等子进程保存完
  [[ "$S" -eq 0 ]] || STATUS=$S
done
"$PY" -B summarize_nonsense.py "$OUT" > /dev/null && echo "updated $OUT/results.md"
exit "$STATUS"
