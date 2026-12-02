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
# 用法：sbatch --job-name=vla-<套件> --output=/projects/Zeroshot/logs/vla-adapter-eval-<套件>-%j.out job_eval.sh <套件> [--smoke]
# 套件：libero_spatial / libero_object / libero_goal / libero_10。一个作业评测一个套件的 VLA-Adapter Pro 官方模型。
# 输出：runs/vla-adapter-eval/vla_adapter_LIBERO-<套件>-Pro/。已完成的任务自动跳过，超时后重新提交即可接着评测。
set -euo pipefail
ROOT=/projects/Zeroshot
PY="$ROOT/envs/vla-adapter-v1/bin/python"
PKG="$ROOT/vla_adapter_eval_v1"
SUITE="$1"; shift
case "$SUITE" in
  libero_spatial) CK=LIBERO-Spatial-Pro ;;
  libero_object) CK=LIBERO-Object-Pro ;;
  libero_goal) CK=LIBERO-Goal-Pro ;;
  libero_10) CK=LIBERO-Long-Pro ;;
  *) echo "Unknown suite $SUITE"; exit 1 ;;
esac
OUT="$ROOT/runs/vla-adapter-eval"
[[ "${1:-}" == "--smoke" ]] && OUT="$ROOT/runs/vla-adapter-eval-smoke"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MPLCONFIGDIR="$OUT/_cache/matplotlib" NUMBA_CACHE_DIR="$OUT/_cache/numba" WANDB_MODE=disabled
mkdir -p "$OUT/_cache"
cd "$PKG"
sha256sum -c --quiet SHA256SUMS
echo "VLA-ADAPTER EVAL $SUITE ($CK)  job ${SLURM_JOB_ID}  node $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
CHILD=
stop_child() { if [[ -n "$CHILD" ]]; then kill -USR1 "$CHILD" || true; fi; }
trap stop_child USR1 TERM
"$PY" -B -u evaluate_vla_adapter.py --vla-root "$ROOT/vla_adapter_src" --checkpoint "$ROOT/vla_adapter_ckpt/$CK" \
  --suite "$SUITE" --libero-root "$ROOT/libero_runtime_v1" --output-root "$OUT" --max-seconds 36000 "$@" &
CHILD=$!
set +e
wait "$CHILD"
STATUS=$?
if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; STATUS=$?; fi
echo "EVAL JOB DONE status $STATUS"
exit "$STATUS"
