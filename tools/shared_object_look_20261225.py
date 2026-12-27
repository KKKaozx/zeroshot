"""1. independent recount from the raw episodes. 2. EXPLORATORY, written after seeing results.json: which noun matters for the default task."""
import collections, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; s_ = importlib.util.spec_from_file_location('a', R/'tools/shared_object_test_20261225.py'); a = importlib.util.module_from_spec(s_); s_.loader.exec_module(a)
E = collections.defaultdict(list)
for f in sorted((R/'reports/formal_vla_para_20261220').glob('state*_task*.jsonl')):
    for l in open(f, encoding='utf-8'): r = json.loads(l); [E[i].append(r) for i in set(r['ids'])]
rows = a.sentences(); fail, dest = [], []
for r in rows:
    ep = E[r['key']]; assert len(ep) == 5, (r['key'], len(ep)); bad = [e for e in ep if not e['success']]; c = collections.Counter(); first = {}; hit = 0
    for e in bad:
        g = {int(k): v for k, v in e['goal_first_tick'].items() if v > 0 and int(k) != r['task']}; hit += bool(g)
        for k, v in g.items(): c[k] += 1; first[k] = min(v, first.get(k, 999))
    f = len(bad) >= 3; fail.append(f); dest.append(min(c, key=lambda k: (-c[k], first[k], k)) if f and hit and 2*hit >= len(bad) else -1); r['text'] = ep[0]['text']
fail, dest = np.array(fail), np.array(dest); z = json.loads((a.O/'results.json').read_text()); C = np.zeros((10, 10), int)
for r, d in zip(rows, dest): C[r['task'], d] += d >= 0
assert C.tolist() == z['matrix']; print('raw episodes give the same matrix; failed', fail.sum(), 'other task', (dest >= 0).sum())
T = np.array([r['task'] for r in rows]); K = np.array([r['kind'] for r in rows])
wine = [(r, d) for r, d in zip(rows, dest) if r['task'] in (7, 8) and r['kind'] == 'comp' and d >= 0]
for k in (True, False): q = [d == 15-r['task'] for r, d in wine if bool(re.search('wine bottle|bottle of wine', r['text'].lower())) == k]; print('wine tasks, name', 'kept' if k else 'replaced', sum(q), 'of', len(q))
print('\nEXPLORATORY\nby own task: act | obj | comp : failed, other task, default, same object')
for t in range(10): print(t, ' | '.join('%4d %3d %3d %3d' % ((m & fail).sum(), (m & (dest >= 0)).sum(), (m & (dest == 5)).sum(), sum(a.same_o[t, d] for d in dest[m] if d >= 0)) for k in ('act', 'obj', 'comp') for m in [(T == t) & (K == k)]))
print('act destinations:'); [print('  ', T[i], '->', dest[i], rows[i]['text']) for i in np.flatnonzero((K == 'act') & (dest >= 0))]
def effect(name, y, tasks, use, x, g, n=5000):
    i = np.flatnonzero(np.isin(T, tasks) & use); X, G, Y = x[i].astype(float), g[i], y[i].astype(float); o = a.strat(Y, X, G); rng = np.random.default_rng(0); S = [np.flatnonzero(G == s) for s in np.unique(G)]; q = []
    for _ in range(n):
        w = X.copy()
        for s in S: w[s] = X[rng.permutation(s)]
        q.append(a.strat(Y, w, G))
    print('%-52s kept %d/%d replaced %d/%d | difference %+.3f p %.4f | by task %s' % (name, Y[X == 1].sum(), (X == 1).sum(), Y[X == 0].sum(), (X == 0).sum(), o, (1+(np.abs(q) >= abs(o)-1e-12).sum())/(1+n), {t: round(a.strat(Y[u], X[u], G[u]), 2) for t in tasks for u in [T[i] == t]}))
ko = np.array([bool(r['ko']) for r in rows]); kp = np.array([bool(r['kp']) for r in rows]); comp = K == 'comp'; d5 = dest == 5; g_o = 2*T+ko; g_p = 2*T+kp
S = np.load(R/'reports/para_prediction_20261222/sims.npz'); print(S.files[:12])
for ts, n in (((1, 3, 4), 'bowl tasks'), ((6,), 'task 6'), ((7, 8), 'wine tasks'), ((1, 3, 4, 6, 7, 8), 'six tasks')):
    effect(n+': PLACE name -> default, failed', d5, ts, fail & comp, kp, g_o); effect(n+': PLACE name -> default, all sentences', d5, ts, comp, kp, g_o); effect(n+': OBJECT name -> default, failed', d5, ts, fail & comp, ko, g_p)
for t in (3, 4, 6, 7, 8, 1):
    for w, j in (('object', 1), ('place', 2)):
        D = collections.defaultdict(lambda: [0, 0, 0])
        for i in np.flatnonzero((T == t) & (K != 'act')): q = D[rows[i]['cluster'].split('|')[j]]; q[0] += 1; q[1] += fail[i]; q[2] += d5[i]
        print(t, w, 'name: sentences/failed/default', {k: '/'.join(map(str, map(int, v))) for k, v in sorted(D.items(), key=lambda q: -q[1][2]/q[1][0])})
