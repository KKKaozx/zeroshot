"""Teacher email 17: do failed paraphrases of VLA-Adapter go to tasks that share the object or the place with the own task?
Rules and predictions: docs/SHARED_OBJECT_PREDICTIONS_20261225_zh.md, fixed before this program is run on the real outcomes.
  --cells  sentence counts only (text)     --fake  made-up outcomes     (no argument)  real outcomes -> results.json"""
import collections, json, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R/'reports/shared_object_20261225'; DEF = 5
OBJ = {0: 'middle drawer', 1: 'bowl', 2: 'plate', 3: 'bowl', 4: 'bowl', 5: 'bowl', 6: 'cream cheese', 7: 'wine bottle', 8: 'wine bottle', 9: 'stove knob'}
PLACE = {1: 'top drawer', 2: 'stove', 3: 'plate', 4: 'stove', 5: 'cabinet top', 6: 'bowl', 7: 'rack', 8: 'cabinet top'}
NOUNS = {0: 'drawer cabinet', 1: 'drawer bowl', 2: 'plate stove', 3: 'bowl plate', 4: 'bowl stove', 5: 'bowl cabinet', 6: 'cheese bowl', 7: 'wine rack', 8: 'wine cabinet', 9: 'stove'}
same_o = np.array([[a != b and OBJ[a] == OBJ[b] for b in range(10)] for a in range(10)]); same_p = np.array([[a != b and a in PLACE and PLACE.get(a) == PLACE.get(b) for b in range(10)] for a in range(10)])
broad = np.array([[a != b and bool(set(NOUNS[a].split()) & set(NOUNS[b].split())) for b in range(10)] for a in range(10)]); REL = {'object or place': same_o | same_p, 'object': same_o, 'place': same_p, 'any noun': broad}
KO = {1: r'\bbowl', 3: r'\bbowl', 4: r'\bbowl', 7: r'\bwine bottle|\bbottle of wine', 8: r'\bwine bottle|\bbottle of wine', 6: r'\bcream cheese'}; KP = {1: r'\bdrawer', 3: r'\bplate\b', 4: r'\bstove\b', 7: r'\brack\b', 8: r'\bcabinet\b', 6: r'\bbowl'}
low = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^a-z ]', ' ', t.lower())).strip()
FORM = {1: r'open the (.+?) and put the (.+) inside', 6: r'put the (.+) in the (.+)', 8: r'put the (.+) on top of the (.+)', **{t: r'put the (.+) on the (.+)' for t in (3, 4, 7)}}
def sentences():
    P = json.loads((R/'deployment/libero_nonsense_default_v1/para_ids.json').read_text(encoding='utf-8'))['paraphrases']; V = {t: (set(), set()) for t in KO}
    for p in P:
        if p['task_id'] in KO and p['id'].startswith('obj'):
            a, b = re.fullmatch(FORM[p['task_id']], low(p['text'])).groups(); a, b = (b, a) if p['task_id'] == 1 else (a, b); V[p['task_id']][0].add(a); V[p['task_id']][1].add(b)
    find = lambda s, v: max((w for w in v if re.search(r'\b'+w+r'\b', s)), key=len, default='other'); out = []
    for p in P:
        t, s = p['task_id'], low(p['text']); k = t in KO
        out.append(dict(key=p['id'], task=t, kind=p['id'].split('_')[0], ko=bool(re.search(KO[t], s)) if k else None, kp=bool(re.search(KP[t], s)) if k else None, cluster='%d|%s|%s' % (t, find(s, V[t][0]), find(s, V[t][1])) if k else ''))
    return out
def expected(C, n=300):
    """same row and column sums as C, no other structure, diagonal empty"""
    E = 1.-np.eye(10); r, c = C.sum(1), C.sum(0)
    for _ in range(n):
        s = E.sum(1); E *= np.divide(r, s, out=np.zeros(10), where=s > 0)[:, None]; s = E.sum(0); E *= np.divide(c, s, out=np.zeros(10), where=s > 0)
    return E
def sharing(C, n, rng):
    E = expected(C); D = C-E; N = C.sum(); out = {}; Q = [rng.permutation(10) for _ in range(n)]; nd = C.copy(); nd[:, DEF] = 0
    for k, r in REL.items():
        o = (D*r).sum()/N; q = np.array([(D*r[np.ix_(p, p)]).sum()/N for p in Q])
        out[k] = dict(share=float((C*r).sum()/N), expected=float((E*r).sum()/N), nine_equal=float((C.sum(1)*r.sum(1)/9).sum()/N), difference=float(o), p=float((1+(np.abs(q) >= abs(o)-1e-12).sum())/(1+n)), share_without_default=float((nd*r).sum()/max(nd.sum(), 1)))
    return out
def strat(y, x, g):
    """difference in y between x = 1 and x = 0 inside strata g, weight n1 n0 / (n1 + n0)"""
    n1 = np.bincount(g, x, 40); n0 = np.bincount(g, 1-x, 40); w = np.divide(n1*n0, n1+n0, out=np.zeros(40), where=n1+n0 > 0); s1 = np.bincount(g, x*y, 40); s0 = np.bincount(g, (1-x)*y, 40)
    d = np.divide(s1, n1, out=np.zeros(40), where=n1 > 0)-np.divide(s0, n0, out=np.zeros(40), where=n0 > 0); return float((w*d).sum()/w.sum()) if w.sum() else np.nan
def kept(rows, y, tasks, use, n, rng):
    """effect of keeping the object name; strata = task x place name kept"""
    i = [j for j, r in enumerate(rows) if r['task'] in tasks and use[j]]; x = np.array([rows[j]['ko'] for j in i], float); Y = y[i].astype(float); g = np.array([2*rows[j]['task']+rows[j]['kp'] for j in i], int); out = {'kept': int(x.sum()), 'replaced': int((1-x).sum())}
    out['cells'] = {'%d %s %s' % (t, 'object kept' if a else 'object replaced', 'place kept' if b else 'place replaced'): [int(Y[m].sum()), int(m.sum())] for t in tasks for a in (1, 0) for b in (1, 0) for m in [(g == 2*t+b) & (x == a)]}
    if min(out['kept'], out['replaced']) < 10: return dict(out, verdict='undecided')
    o = strat(Y, x, g); q = []; S = [np.flatnonzero(g == s) for s in np.unique(g)]
    for _ in range(n):
        z = x.copy()
        for s in S: z[s] = x[rng.permutation(s)]
        q.append(strat(Y, z, g))
    cl = collections.defaultdict(list)
    for k, j in enumerate(i): cl[rows[j]['cluster']].append(k)
    by = collections.defaultdict(list)
    for c, v in cl.items(): by[c.split('|')[0]].append(np.array(v))
    b = []
    for _ in range(n):
        k = np.concatenate([L[j] for L in by.values() for j in rng.integers(0, len(L), len(L))]); b.append(strat(Y[k], x[k], g[k]))
    m = np.array([rows[j]['ko'] != rows[j]['kp'] for j in i]); one = strat(Y[m], x[m], g[m]//2) if m.any() else np.nan
    p = float((1+(np.abs(q) >= abs(o)-1e-12).sum())/(1+n)); ci = np.nanpercentile(b, [2.5, 97.5]).tolist(); ok = abs(o) >= .1 and p < .05 and (ci[0] > 0 or ci[1] < 0)
    return dict(out, clusters=len(cl), difference=o, p=p, ci_wordings=ci, only_one_noun_changed=None if np.isnan(one) else one, by_task={t: strat(Y[u], x[u], g[u]) for t in tasks for u in [g//2 == t] if u.any()}, verdict=('higher' if o > 0 else 'lower') if ok else 'no clear difference')
def analyse(rows, fail, dest, n=10000, seed=0):
    """fail: failed in >= 3 of 5 states; dest: task performed instead, -1 for none"""
    rng = np.random.default_rng(seed); T = np.array([r['task'] for r in rows]); K = np.array([r['kind'] for r in rows]); C = np.zeros((10, 10)); wrong = fail & (dest >= 0)
    np.add.at(C, (T[wrong], dest[wrong]), 1); res = {'matrix': C.astype(int).tolist(), 'test 1': sharing(C, n, rng)}; comp = K == 'comp'; so = np.array([d >= 0 and same_o[t, d] for t, d in zip(T, dest)])
    res['test 2'] = kept(rows, so, (7, 8), wrong & comp, n, rng); res['test 3'] = kept(rows, dest == DEF, (1, 3, 4), fail & comp, n, rng)
    res['all tasks with a same-object task'] = kept(rows, so, (1, 3, 4, 7, 8), wrong & comp, n, rng); res['test 3 on all sentences'] = kept(rows, wrong & (dest == DEF), (1, 3, 4), comp, n, rng); res['task 6'] = kept(rows, dest == DEF, (6,), fail & comp, n, rng)
    E5 = np.isin(T, (1, 3, 4, 7, 8)); res['by type'] = {k: dict(sentences=int(m.sum()), failed=int((fail & m).sum()), wrong=int((wrong & m).sum()), default=int((wrong & m & (dest == DEF)).sum()), wrong_five=int((wrong & m & E5).sum()), same_object_five=int((so & wrong & m & E5).sum())) for k in ('act', 'obj', 'comp') for m in [K == k]}
    return res
def fake(rows, kind, rng):
    n = len(rows); fail = rng.random(n) < .55; dest = np.full(n, -1)
    for i, r in enumerate(rows):
        t = r['task']
        if t == DEF: continue
        o = np.flatnonzero(same_o[t]); rec = r['ko'] if r['ko'] is not None else False; pd = .3
        if kind == 'recognised object' and t in (1, 3, 4): pd = .45 if rec else .2
        if kind == 'same object' and len(o) and rec and rng.random() < .3: dest[i] = rng.choice(o); continue
        if rng.random() < pd: dest[i] = DEF
        elif rng.random() < .15: dest[i] = rng.choice([d for d in range(10) if d != t])
    return fail, dest
if __name__ == '__main__':
    rows = sentences()
    if '--cells' in sys.argv:
        for t in KO: print(t, {k: {('O' if a else 'o')+('P' if b else 'p'): sum(r['task'] == t and r['kind'] == k and r['ko'] == a and r['kp'] == b for r in rows) for a in (1, 0) for b in (1, 0)} for k in ('act', 'obj', 'comp')}, 'wordings', len({r['cluster'] for r in rows if r['task'] == t and r['kind'] == 'comp'}), 'unmatched', sum('other' in r['cluster'] for r in rows if r['task'] == t and r['kind'] == 'comp'))
        for k, r in REL.items(): print(k, [(a, b) for a in range(10) for b in range(a+1, 10) if r[a, b]])
    elif '--fake' in sys.argv:
        for kind in ('only default', 'recognised object', 'same object'):
            H = collections.Counter(); m = 60
            for s in range(m):
                q = analyse(rows, *fake(rows, kind, np.random.default_rng(s)), n=300, seed=s); H['test 1'] += q['test 1']['object or place']['p'] < .05 and q['test 1']['object or place']['difference'] > 0
                for t in ('test 2', 'test 3'): H[t+' '+q[t]['verdict']] += 1
            print('%-18s' % kind, {k: '%d/%d' % (v, m) for k, v in H.items()})
    else:
        z = np.load(R/'reports/para_prediction_20261222/per_sentence.npz'); at = {k: i for i, k in enumerate(z['key'])}; i = [at[r['key']] for r in rows]; assert len(at) == 3888 and (z['task'][i] == [r['task'] for r in rows]).all()
        fail = z['Y_fail'][i]; dest = np.where(z['Y_other'][i], z['Y_perf'][i], -1); T_ = z['task'][i]; w_ = dest >= 0; assert not (dest == T_).any() and w_.sum() == 739 and (dest == DEF).sum() == 554, 'destinations differ from the table of 2026-12-22'; res = analyse(rows, fail, dest); assert not (O/'results.json').exists(), 'already run'
        (O/'results.json').write_text(json.dumps(res, indent=1), encoding='utf-8'); print(json.dumps(res, indent=1))
