#!/usr/bin/env bash
# 本机（Git Bash）评测 VIOLA 模型。已完成的任务自动跳过，可以随时停，再运行会接着跑。
# 用法：bash deployment/viola_to_libero_suites_v1/run_local.sh smoke    小测（Goal、Spatial 各 2 个任务）
#       bash deployment/viola_to_libero_suites_v1/run_local.sh full     正式评测
# 每个任务单独开一个进程（跑完就释放内存），同时最多 2 个环境。内存不够时程序自己停（退出码 3），整个脚本也停。
# 每个任务开始前，如果《守望先锋》在运行，就等它关掉（它会占满内存和显卡）。
set -uo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:?smoke 或 full}
T='D:\ntu_related\dissertation\Zero_shot\training_cache\tmp\viola'
mkdir -p training_cache/tmp/viola
export TMP="$T" TEMP="$T" MPLCONFIGDIR="$T" NUMBA_CACHE_DIR="$T"
game() { tasklist //FI "IMAGENAME eq Overwatch.exe" 2>/dev/null | grep -qi overwatch; }
wait_game() { while game; do sleep 60; done; }
if [[ "$MODE" == smoke ]]; then
  RUNS="libero_goal:libero libero_spatial:libero"; OUT=reports/viola_to_libero_suites_smoke_mem_20261202; TASKS="0 3"; EXTRA="--smoke"
elif [[ "$MODE" == full ]]; then
  RUNS="libero_object:libero libero_goal:libero libero_spatial:libero libero_object:viola_sort"; OUT=reports/viola_to_libero_suites_20261202; TASKS="0 1 2 3 4 5 6 7 8 9"; EXTRA=""
else
  echo "smoke 或 full"; exit 2
fi
FAILED=0
for r in $RUNS; do
  for t in $TASKS; do
    [[ -f "$OUT/${r%%:*}_${r##*:}/task_$t.json" ]] && continue
    wait_game
    training_cache/libero_native_env_v1/Scripts/python.exe -B -X utf8 deployment/viola_to_libero_suites_v1/evaluate_viola_suites.py       --suite "${r%%:*}" --text "${r##*:}" --output-root "$OUT" --parallel 2 --tasks $t $EXTRA 2>&1 | grep -E "TASK_DONE|RUN_DONE|only |Traceback|Error|MEMORY_STOP"
    code=${PIPESTATUS[0]}
    if [[ $code -ne 0 ]]; then FAILED=1; echo "FAILED $r task $t code $code"; fi
    if [[ $code -eq 3 ]]; then echo "STOPPED memory"; exit 3; fi
  done
done
echo "DONE $MODE failed=$FAILED"
exit $FAILED
