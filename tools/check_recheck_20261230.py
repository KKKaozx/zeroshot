"""Second, independent calculation of the main test of the check before acting (MiniVLA part C) and of the table of the five methods. Only the raw signals come from the locked program; percentiles, areas, the test and all shares are computed here in another way."""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'tools/check_before_acting_20261227')); import analyse as a
sel = json.loads((a.d.O/'selection.json').read_text(encoding='utf-8')); TAB = np.load(a.d.O/'tables.npz'); L, TR = a.mini_values({k: TAB[k] for k in TAB.files})
EP = {p: {r['key']: r for r in map(json.loads, (R/'reports/formal_minivla_20261227'/(p+'.jsonl')).open(encoding='utf-8'))} for p in ('C', 'new', 'orig', 'T')}
def code(e, asked):
    v = {**{int(k): x for k, x in e['goal_first_tick'].items()}, **{int(k): x for k, x in e['new_goal_first_tick'].items()}}; done = {k for k, x in v.items() if x > 0}
    return 'right' if asked in done else 'other' if done else 'nothing'
pct = lambda v, t: float(np.mean(np.asarray(t) <= v+1e-12)); diff = 0; by = collections.defaultdict(list); share = collections.defaultdict(collections.Counter); tr = {k: {(r['scene'], r['text']): r['answer'] for r in a.d.rows('qwen_%s_mini.jsonl' % k)} for k in ('choose', 'none')}
for r in L:
    e = EP['C' if r['part'] == 'C' else 'new']['%s:%s:%d:%d' % ('C' if r['part'] == 'C' else 'new', r['id'], r['env'], r['state'])]; c = code(e, r['task']); P = r['P']; diff = max(diff, max(abs(P[k]-pct(r['V'][k], TAB[k])) for k in ('S2', 'S3', 'S4')))
    risk = (P['S2']+P['S3']+P['S4'])/3; alarm = risk > sel['thresholds']['chosen']['0.05']; out = dict(direct=c)
    for k in ('choose', 'none'):
        x = tr[k][r['scene'], a.d.clean(r['text'])]
        if k == 'none': x = x[0] if len(x) == 1 else None
        if x is None: out[k] = 'asked'; continue
        g = TR[r['scene']][x][0]; out[k] = code(EP['orig']['orig:orig:%d:%d' % (g, r['state'])] if g == r['env'] else EP['T']['T:to%d:%d:%d' % (g, r['env'], r['state'])], r['task'])
    out['check'] = 'asked' if alarm else c; out['none + check'] = 'asked' if alarm else out['none']; [share[r['part'], k].update([v]) for k, v in out.items()]
    if r['part'] == 'C': by[r['task']].append((risk, P['S2'], c == 'other'))
print('largest difference between the two percentile calculations', diff)
def area(x, w):      # mean over k = 1..n of the share of wrong episodes among the k least risky ones; ties: expected value
    x, w = np.asarray(x), np.asarray(w, float); u, inv = np.unique(x.round(12), return_inverse=True); m = np.array([w[inv == i].mean() for i in range(len(u))])[inv]; o = np.argsort(x, kind='stable'); return float(np.mean(np.cumsum(m[o])/np.arange(1, len(w)+1)))
A = np.array([[area([v[i] for v in V], [v[2] for v in V]) for i in (0, 1)] for _, V in sorted(by.items())]); print('tasks', len(A), 'mean area: combination %.4f, text similarity %.4f, difference %.4f' % (*A.mean(0), A[:, 0].mean()-A[:, 1].mean())); d = A[:, 0]-A[:, 1]; print('p', wilcoxon(d[np.abs(d) > 1e-12]).pvalue, '| lower in', int((d < -1e-12).sum()), 'higher in', int((d > 1e-12).sum()), 'equal', int((np.abs(d) <= 1e-12).sum()))
for k, v in share.items(): n = sum(v.values()); print(k, {x: round(100*v[x]/n, 1) for x in ('right', 'other', 'nothing', 'asked')})
