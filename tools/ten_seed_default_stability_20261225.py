"""Teacher email 17: is the default task of each seed stable? States 0-24 against 25-49, plus random splits of the states and a comparison of seeds. -> stability.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; s_ = importlib.util.spec_from_file_location('a', R/'tools/ten_seed_default_20261223.py'); a = importlib.util.module_from_spec(s_); s_.loader.exec_module(a)
E, _, _ = a.load(a.O/'cluster_20261224/libero-empty-default-v1', Path('no_such_folder')); out = {}; rng = np.random.default_rng(0)
def top(c, m=1): return int(c.argmax()) if c.max() >= m and (c == c.max()).sum() == 1 else None
def cos(x, y): return float(x@y/np.sqrt((x@x)*(y@y))) if x.any() and y.any() else np.nan
N = {}
for (c, s), eps in E.items():
    T = np.zeros((50, 10))                                       # state x first completed task
    for e in eps:
        g = a.earliest(e['first_tick'])
        if g >= 0: T[e['init_state'], g] += 1
    N[c, s] = T
splits = np.stack([rng.permutation(50) < 25 for _ in range(2000)])
for c in ('none', 'paraphrase'):
    rows = {}
    for s in a.SEEDS:
        T = N[c, s]; h = T[:25].sum(0), T[25:].sum(0); full = a.default_of([(a.earliest(e['first_tick']), {int(k) for k, v in e['first_tick'].items() if v > 0}) for e in E[c, s]])[0]
        A = splits@T; B = T.sum(0)-A; same = np.mean([top(x) is not None and top(x) == top(y) for x, y in zip(A, B)])
        bt = rng.integers(0, 50, (2000, 50)); keep = np.mean([top(T[i].sum(0)) == full for i in bt]) if full is not None else None
        rows[s] = dict(default=full, first=h[0].tolist(), second=h[1].tolist(), top_first=top(h[0]), top_second=top(h[1]), same_top_random_split=float(same), bootstrap_keeps_default=None if keep is None else float(keep))
        n = lambda t: '-' if t is None else a.TASK[t]
        print('%-10s s%d default %-6s | top 0-24 %-6s (%d of %d) top 25-49 %-6s (%d of %d) | random splits same top %.2f | bootstrap keeps %s' % (c, s, n(full), n(rows[s]['top_first']), h[0].max(), h[0].sum(), n(rows[s]['top_second']), h[1].max(), h[1].sum(), same, '-' if keep is None else '%.2f' % keep))
    H = [(N[c, s][:25].sum(0), N[c, s][25:].sum(0)) for s in a.SEEDS]; M = np.array([[cos(H[i][0], H[j][1]) for j in range(10)] for i in range(10)]); w = np.nanmean(np.diag(M)); b = np.nanmean(M[~np.eye(10, dtype=bool)])
    P = [rng.permutation(10) for _ in range(10000)]; p = (1+sum(np.nanmean(M[np.arange(10), q]) >= w-1e-12 for q in P))/10001
    out[c] = dict(rows=rows, within=float(w), between=float(b), p=float(p)); print(c, 'similarity of halves: same seed %.2f, different seeds %.2f, permutation p %.4f' % (w, b, p))
(a.O/'stability.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
