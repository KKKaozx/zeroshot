#!/usr/bin/env bash
# 执行方式对比：6 万次模型，10 个任务 x 初始状态 0-19，和原评测的同一批初始状态配对比较。
#   hyst05      夹爪迟滞 0.5，每次执行 4 步
#   exec2       不加迟滞，每次执行 2 步
#   hyst05_exec2 两者都加
# 每个任务单独启动；内存不够时并行数 10 -> 5 -> 2；已完成的任务跳过。
cd /d/ntu_related/dissertation/Zero_shot
export TMP=D:/ntu_related/dissertation/Zero_shot/training_cache/tmp TEMP=D:/ntu_related/dissertation/Zero_shot/training_cache/tmp
PY=training_cache/libero_native_env_v1/Scripts/python.exe
EVAL=tools/evaluate_suite_exec_variants_20261111.py
CK=reports/libero_suite_pilot_1733730/policy_60000.pt
run() {  # name, extra args
  name=$1; shift; out=reports/libero_suite_pilot_1733730/exec_variants/$name
  echo "=== $name start $(date)"
  for t in 0 1 2 3 4 5 6 7 8 9; do
    [[ -e $out/task_$t.json ]] && continue
    ok=0
    for par in 10 5 2; do
      if $PY $EVAL --checkpoint $CK --output $out --tasks $t --episodes-per-task 20 --gifs-per-task 1 --parallel $par "$@"; then
        echo "PARALLEL $name task $t = $par"; ok=1; break
      fi
      echo "RETRY $name task $t (parallel $par failed)"
    done
    [[ $ok == 1 ]] || { echo "FAILED $name task $t"; exit 1; }
  done
  $PY $EVAL --checkpoint $CK --output $out --tasks 99 --episodes-per-task 20 "$@" | tail -1
  echo "=== $name done $(date)"
}
run hyst05 --gripper-hysteresis 0.5
run exec2 --exec-steps 2
run hyst05_exec2 --gripper-hysteresis 0.5 --exec-steps 2
