"""执行方式对比的汇总：6 万次模型，各方式和原评测在同一批初始状态（0-19）上配对比较。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/compare_exec_variants_20261111.py
输出：屏幕表格 + reports/libero_suite_pilot_1733730/exec_variants/comparison.json
"""
import json
from pathlib import Path

import numpy as np

R = Path('reports/libero_suite_pilot_1733730')
V = R / 'exec_variants'
N = 20


def load(folder, t):
    p = folder / ('task_%d.json' % t)
    if not p.exists():
        return None
    eps = sorted(json.loads(p.read_text(encoding='utf-8'))['episodes'], key=lambda e: e['episode'])
    eps = [e for e in eps if e['episode'] < N]
    return eps if len(eps) == N else None


def main():
    names = ['baseline'] + [n for n in ('hyst05', 'exec2', 'hyst05_exec2') if (V / n).is_dir()]
    folders = {'baseline': R / 'eval_60000', **{n: V / n for n in names[1:]}}
    tasks = json.loads((Path('deployment/libero_suite_pilot_v1/tasks.json')).read_text(encoding='utf-8'))
    table, succ = {}, {}
    for n in names:
        rows = [load(folders[n], t['task_id']) for t in tasks]
        if any(r is None for r in rows):
            print('未完成：', n, '（已完成任务 %d/10）' % sum(r is not None for r in rows))
            continue
        succ[n] = np.array([[e['success'] for e in r] for r in rows], dtype=float)
        table[n] = {'per_task': [int(s.sum()) for s in succ[n]], 'total': int(succ[n].sum()),
                    'fail_median_switches': [int(np.median([e['gripper_switches'] for e in r if not e['success']] or [0])) for r in rows]}
    print('任务'.ljust(60), ' '.join(n.rjust(13) for n in table))
    for i, t in enumerate(tasks):
        print(t['task'][:58].ljust(60), ' '.join(('%d/20' % table[n]['per_task'][i]).rjust(13) for n in table))
    print('合计'.ljust(60), ' '.join(('%d/200' % table[n]['total']).rjust(13) for n in table))
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, N, (len(tasks), N)) for _ in range(5000)]
    result = {'episodes_per_task': N, 'start_states': '0-19', 'table': table, 'paired_vs_baseline': {}}
    for n in table:
        if n == 'baseline':
            continue
        diff = succ[n] - succ['baseline']
        bs = [np.take_along_axis(diff, i, 1).mean() for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        result['paired_vs_baseline'][n] = {'diff_points': 100 * diff.mean(), 'ci95': [100 * lo, 100 * hi]}
        print('%s 减 baseline：%+.1f 点（95%% 区间 %+.1f 到 %+.1f）' % (n, 100 * diff.mean(), 100 * lo, 100 * hi))
    (V / 'comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
