#!/usr/bin/env bash
# 依次评测 4 份试跑模型（每份 10 任务 x 50 回合）。
# 每个任务单独启动一次程序（做完就退出，释放仿真环境的内存）；已完成的任务会跳过，可随时重跑。
# 内存不够时（MuJoCo "Could not allocate memory"）自动减少同时跑的回合数重试：10 -> 5 -> 2。
cd /d/ntu_related/dissertation/Zero_shot
export TMP=D:/ntu_related/dissertation/Zero_shot/training_cache/tmp TEMP=D:/ntu_related/dissertation/Zero_shot/training_cache/tmp
PY=training_cache/libero_native_env_v1/Scripts/python.exe
EVAL=deployment/libero_suite_pilot_v1/evaluate_suite.py
for n in 30000 60000 90000 120000; do
  ck=reports/libero_suite_pilot_1733730/policy_$n.pt
  out=reports/libero_suite_pilot_1733730/eval_$n
  echo "=== eval $n start $(date)"
  for t in 0 1 2 3 4 5 6 7 8 9; do
    [[ -e $out/task_$t.json ]] && continue
    ok=0
    for par in 10 5 2; do
      if $PY $EVAL --checkpoint $ck --output $out --tasks $t --parallel $par; then
        echo "PARALLEL $n task $t = $par"; ok=1; break
      fi
      echo "RETRY $n task $t (parallel $par failed)"
    done
    [[ $ok == 1 ]] || { echo "FAILED $n task $t"; exit 1; }
  done
  $PY $EVAL --checkpoint $ck --output $out --tasks 99 | tail -1
  echo "=== eval $n done $(date)"
done
