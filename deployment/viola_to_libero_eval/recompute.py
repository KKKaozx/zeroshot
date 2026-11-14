"""从已保存的 records.json 重算指标（不重跑仿真），写 report_recomputed.json；原 report.json 保留。

用于修正第一次 B3 运行时把 "<物体>_to_robot0_eef" 相对位置当成物体的错误。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import episode_metrics, read, write  # noqa: E402


def main(out):
    out = Path(out)
    report = read(out / 'report.json')
    episodes = []
    for e in report['episodes']:
        records = read(out / e['task'] / f"demo_{e['demo']}" / 'records.json')
        episodes.append({**{k: e[k] for k in ('task', 'demo', 'target', 'instruction_given', 'native_ticks')},
                         **episode_metrics(records, e['target'])})
    summary = {'episodes': len(episodes),
               **{k: sum(e[k] for e in episodes) for k in ('success', 'target_lifted', 'any_lifted')},
               'mean_initial_dist_target_m': float(np.mean([e['initial_dist_target_m'] for e in episodes])),
               'mean_min_dist_target_m': float(np.mean([e['min_dist_target_m'] for e in episodes])),
               'mean_net_drift_m': float(np.mean([e['net_drift_m'] for e in episodes]))}
    write(out / 'report_recomputed.json', {'source': 'records.json of each episode; metrics from evaluate.episode_metrics',
                                           'policy': report['policy'], 'episodes': episodes, 'summary': summary})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
