"""Applies the rule in docs/DEFAULT_TASK_TEST_20261222_zh.md. Written before any episode of the 150 was looked at."""
import collections, json, numpy as np
from pathlib import Path
O = Path(__file__).resolve().parents[1]/'reports/default_task_20261222'; R = [json.loads(l) for l in open(O/'episodes.jsonl', encoding='utf-8')]
assert len({r['key'] for r in R}) == len(R); print('episodes', len(R)); N = 'empty neutral nonsense'.split()
def did(r): g = {int(k): v for k, v in r['goal_first_tick'].items() if v > 0}; return min(g, key=lambda k: (g[k], k)) if g else -1
for r in R: r['did'] = did(r)
def show(rows, name):
    c = collections.Counter(r['did'] for r in rows); done = len(rows)-c[-1]; print('%-22s n %3d completed %3d (%.0f%%) | bowl on cabinet %d = %.0f%% of completions |' % (name, len(rows), done, 100*done/len(rows), c[5], 100*c[5]/max(done, 1)), c.most_common()); return c, done
top = []
for n in N: c, d = show([r for r in R if r['instruction'] == n], n); c.pop(-1, None); top.append(c.most_common(1)[0][0] == 5)
c, d = show(R, 'all'); show([r for r in R if not (r['instruction'] == 'empty' and r['state'] == 0)], 'without the 10 seen'); c.pop(-1, None)
rng = np.random.default_rng(0); a = np.array([[sum(r['did'] == 5 for r in R if r['scene'] == t), sum(r['did'] >= 0 for r in R if r['scene'] == t)] for t in range(10)]); i = rng.integers(0, 10, (10000, 10)); print('share, 95%% interval over scenes', np.percentile(a[i, 0].sum(1)/a[i, 1].sum(1), [2.5, 97.5]).round(2), 'by scene', a.tolist())
print('own task of the scene completed', sum(r['did'] == r['scene'] for r in R)); t, k = c.most_common(1)[0]
print('RULE:', 'descriptive only' if d < 30 else 'NOT SUPPORTED' if t != 5 else 'SUPPORTED' if k >= d/2 and sum(top) >= 2 else 'PARTLY SUPPORTED', '| most frequent per instruction is bowl on cabinet:', dict(zip(N, top)))
