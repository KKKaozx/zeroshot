"""Existing ten seeds, empty instruction: share of the completions that move the bowl (tasks 1, 3, 4, 5), and which object is moved first in all episodes. Basis for the design and power of the new arm. Known results, not a test."""
import json, sys, numpy as np, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]; Q = R/'reports/ten_seed_default_20261223'; B = (1, 3, 4, 5); z = np.load(R/'reports/bowl_demos_20261225/demos.npz')
P = np.stack([z['path'][z['task'] == t].mean(0) for t in range(10)])*100; d = lambda k: np.sqrt(((P[:, None, 1:k+1]-P[None, :, 1:k+1])**2).sum(-1).mean(-1))
for k in (16, 32): D = d(k); print('first %d steps, mean distance between task mean paths (cm): among tasks 3,4,5: %s; nearest other task of each of the ten: %s' % (k, [round(D[i, j], 1) for i, j in ((3, 4), (3, 5), (4, 5))], [(t, int(np.argsort(D[t])[1]), round(np.sort(D[t])[1], 1)) for t in range(10)]))
root = sorted({p.parent.parent for p in Q.glob('cluster_*/**/libero_goal_none_s*/task_0.json') if 'nonsense' not in str(p)}); print(root); out = {}
for c in ('none', 'paraphrase'):
    S = []
    for s in range(42, 52):
        f = [r/('libero_goal_%s_s%d' % (c, s)) for r in root if (r/('libero_goal_%s_s%d' % (c, s))/'task_9.json').exists()][0]; e = [x for t in range(10) for x in json.loads((f/('task_%d.json' % t)).read_text(encoding='utf-8'))['episodes']]
        kinds = collections.Counter(x.get('kind') for x in e); e = [x for x in e if x.get('kind') in ('empty', None)]
        done = [min(((v, int(k)) for k, v in x['first_tick'].items() if v > 0), default=(0, -1))[1] for x in e]; n = sum(g >= 0 for g in done); b = sum(g in B for g in done)
        mv = [min(((v, k) for k, v in x['first_moved_tick'].items()), default=(0, ''))[1] for x in e]; m = sum(bool(q) for q in mv); mb = sum(q.startswith('akita') for q in mv); S.append((len(e), n, b/max(n, 1), b, m, mb/max(m, 1))); print(c, s, len(e), 'completions', n, 'bowl', b, 'share %.2f' % (b/max(n, 1)), '| something moved', m, 'bowl first %.2f' % (mb/max(m, 1)), dict(kinds) if s == 42 else '', dict(collections.Counter(g for g in done if g >= 0)))
    S = np.array(S, float); out[c] = S.tolist(); print(c, 'share: mean %.2f sd %.2f; first five seeds %.2f sd %.2f | bowl moved first: mean %.2f sd %.2f; first five %.2f sd %.2f | bowl completions per episode %.3f' % (S[:, 2].mean(), S[:, 2].std(ddof=1), S[:5, 2].mean(), S[:5, 2].std(ddof=1), S[:, 5].mean(), S[:, 5].std(ddof=1), S[:5, 5].mean(), S[:5, 5].std(ddof=1), S[:, 3].sum()/S[:, 0].sum()))
(R/'reports/bowl_demos_20261225/existing_share.json').write_text(json.dumps(out))
