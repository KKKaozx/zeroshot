"""四条件实验：没见过的换说法会不会让策略停住（预测文件第 6 节）。只读三个种子已有的记录。"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1]/'reports/cluster_old_results_20261220/libero-4cond-v1-eval'
out = {}
for suite in ('goal', 'object'):
    for cond in ('none', 'paraphrase', 'counterfactual', 'combined'):
        for seed in (42, 43, 44):
            o, p = [], []
            for t in range(10):
                e = json.loads((R/('libero_%s_%s_s%d' % (suite, cond, seed))/('task_%d.json' % t)).read_text(encoding='utf-8'))['episodes']; org = {x['init_state']: x for x in e if x['kind'] == 'original'}
                for x in e:
                    if x['kind'] == 'paraphrase': p.append(x); o.append(org[x['init_state']])
            assert len(p) == 250; med = lambda v: sorted(x['eef_path'] for x in v)[len(v)//2]
            out['%s %s s%d' % (suite, cond, seed)] = {**{'%d cm' % c: [sum(x['eef_path'] < c/100 for x in v)/250 for v in (o, p)] for c in (5, 10, 20)}, 'median path': [med(o), med(p)], 'success': [sum(x['success'] for x in v)/250 for v in (o, p)],
                'min path': [min(x['eef_path'] for x in v) for v in (o, p)], 'pairs orig moved, para still (10 cm)': sum(a['eef_path'] >= .1 > b['eef_path'] for a, b in zip(o, p))}
(Path(__file__).resolve().parents[1]/'reports/default_explanation_20261223/hold_still.json').write_text(json.dumps(out, indent=1))
for k, v in out.items(): print('%-26s' % k, ' | '.join('%s orig %.1f%% para %.1f%%' % (c, 100*v[c][0], 100*v[c][1]) for c in ('5 cm', '10 cm', '20 cm')), '| median path %.2f %.2f | min %.2f %.2f | success %.2f %.2f' % (*v['median path'], *v['min path'], *v['success']))
