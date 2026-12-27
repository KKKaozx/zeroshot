"""Independent recomputation of the main numbers from the raw episode files and the raw representations (no code shared with para_analysis)."""
import json, glob, collections, numpy as np
ep = collections.defaultdict(list)
for f in glob.glob('reports/formal_vla_para_20261220/state*_task*.jsonl'):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l); ep[r['ids'][0]].append(r)
S = dict(np.load('reports/para_prediction_20261222/sims.npz')); pos = {k: i for i, k in enumerate(S['key'].tolist())}
grp = collections.defaultdict(lambda: ([], [])); perf = {}; status = collections.Counter()
for k, rows in ep.items():
    if k.startswith('original'): continue
    t = rows[0]['task_id']; bad = [r for r in rows if not r['success']]
    if len(bad) < 3: grp[t][1].append(k); status['ok'] += 1; continue
    hits = [{int(g): v for g, v in r['goal_first_tick'].items() if int(g) != t} for r in bad]; n = sum(1 for h in hits if h)
    if 2*n >= len(bad) and n:
        c = collections.Counter(g for h in hits for g in h); top = max(c.values()); cand = [g for g in c if c[g] == top]
        perf[k] = min(cand, key=lambda g: min(h[g] for h in hits if g in h)); grp[t][0].append(k); status['other'] += 1
    else: status['fail only'] += 1
U = [t for t in range(10) if len(grp[t][0]) >= 10 and len(grp[t][1]) >= 10]; print(dict(status), 'eligible', U)
def sim(q, k): i = pos[k]; return S['B'][i, 24] if q == 'B' else S['A'][i, 0] if q == 'A' else S['E'][i].mean(0) if q == 'E' else S[q][i, :, 24].mean(0)
def mar(q, k, t): s = sim(q, k); return s[t]-max(s[j] for j in range(10) if j != t)
def near(q, k, t): s = sim(q, k); return max((j for j in range(10) if j != t), key=lambda j: s[j])
hit = {}
for q in 'ABCDE':
    au, neg, tot = [], 0, 0; hit[q] = {}
    for t in U:
        a = np.array([mar(q, k, t) for k in grp[t][0]]); b = np.array([mar(q, k, t) for k in grp[t][1]]); au.append(((a[:, None] < b).sum()+.5*(a[:, None] == b).sum())/(len(a)*len(b))); neg += (a < 0).sum(); tot += len(a)
        hit[q][t] = [near(q, k, t) == perf[k] for k in grp[t][0]]
    own = np.mean([mar(q, k, int(S['task'][pos[k]])) > 0 for k in ep if not k.startswith('original')]); ownf = np.mean([mar(q, k, t) > 0 for t in range(10) for k in grp[t][0]])
    print(q, 'AUC %.4f negative %.4f top1 %.4f | nearest to own: all sentences %.3f, failures with another task %.3f' % (np.mean(au), neg/tot, np.mean(sum(hit[q].values(), [])), own, ownf))
rng = np.random.default_rng(0)
for a, b in ('BA', 'DE', 'CA'):
    d = [(sum(hit[a][t])-sum(hit[b][t]), len(hit[a][t])) for t in U]; i = rng.integers(0, len(U), (10000, len(U))); d = np.array(d); print('top1', a, '-', b, round(d[:, 0].sum()/d[:, 1].sum(), 3), 'task bootstrap', np.percentile(d[i, 0].sum(1)/d[i, 1].sum(1), [2.5, 97.5]).round(3))
# direct check of one place-B and one place-D similarity from the raw files
F = 'reports/formal_vla_para_20261220/repr/'; k = 'act_pragmatical_hint_eval6_ver6'; L = [np.load(F+'language/task%d.npz' % t)['original_eval%d' % t][24].astype(float).mean(0) for t in range(10)]; m = np.mean(L, 0); x = np.load(F+'language/task6.npz')[k][24].astype(float).mean(0)-m
print('raw B check', max(abs(x@(l-m)/np.linalg.norm(x)/np.linalg.norm(l-m)-S['B'][pos[k], 24, j]) for j, l in enumerate(L)))
p = collections.Counter(perf.values()); n5 = sum(1 for k in perf if ep[k][0]['task_id'] != 5); print('performed task', dict(p), 'bowl on cabinet %.3f of %d' % (p[5]/n5, n5))
