#!/usr/bin/env bash
# 本机（Windows Git Bash）依次评测 4 个套件的 VLA-Adapter Pro 官方模型。已完成的任务自动跳过。
# 用法：bash deployment/vla_adapter_eval_v1/run_local_all.sh   （在项目根目录运行）
set -uo pipefail
cd "$(dirname "$0")/../.."
T='D:\ntu_related\dissertation\Zero_shot\training_cache\tmp'
export TMP="$T\\vla" TEMP="$T\\vla" HF_HOME="$T\\hf_home" MPLCONFIGDIR="$T\\mpl" WANDB_MODE=disabled TF_CPP_MIN_LOG_LEVEL=2
for pair in libero_spatial:LIBERO-Spatial-Pro libero_object:LIBERO-Object-Pro libero_goal:LIBERO-Goal-Pro libero_10:LIBERO-Long-Pro; do
  suite=${pair%%:*}; ck=${pair##*:}
  training_cache/vla_adapter_env/python.exe -X utf8 deployment/vla_adapter_eval_v1/evaluate_vla_adapter.py \
    --vla-root training_cache/vla_adapter_src --checkpoint "training_cache/vla_adapter_ckpt/$ck" --suite "$suite" \
    --libero-root training_cache/libero_author_8f1084e --output-root reports/vla_adapter_eval_local 2>&1 \
    | grep -E "TASK_DONE|RUN_DONE|SKIP|ERROR|Traceback|Error"
done
echo ALL_SUITES_DONE
