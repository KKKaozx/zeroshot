"""Six tests of docs/DEFAULT_EXPLANATION_PREDICTIONS_20261223_zh.md; details in reports/default_explanation_20261223/IMPLEMENTATION_CHOICES.md
--fake default|nearest|mean|none : synthetic first chunks and outcomes, to test the program. Without it: the saved run -> results.json"""
import collections, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R/'tools')]; import para_stats_20261222 as st, para_analysis_20261222 as pa
O = R/'reports/default_explanation_20261223'; OLD = R/'reports/para_prediction_20261222'; DEF = 5; N = 10000
fake = sys.argv[sys.argv.index('--fake')+1] if '--fake' in sys.argv else None

def close(E, ref, emp, frame, task, sd):
    """-> closeness [n, 12]: ten originals (own = nan), mean of originals, empty; and distance to own"""
    use = sd > 1e-3; X = (E/np.where(use, sd, 1))[..., use]; Rf = (ref/np.where(use, sd, 1))[..., use]; Em = (emp/np.where(use, sd, 1))[..., use]
    T = np.concatenate([Rf, Rf.mean(1, keepdims=True), Em[:, None]], 1); d = lambda a, b: np.sqrt(((a-b)**2).mean((-1, -2)))
    out = np.zeros((len(E), 5, 12)); own = np.zeros((len(E), 5))
    for s in range(5):
        G = T[frame[:, s]]; o = G[np.arange(len(E)), task]; own[:, s] = d(X[:, s], o); base = d(o[:, None], G); base[np.arange(len(E)), task] = np.nan
        out[:, s] = 1-d(X[:, s][:, None], G)/base
    return out.mean(1), own.mean(1)
def spearman(x, y, task, use, seed=0, n=N):
    rng = np.random.default_rng(seed); v, tot = [], np.zeros(n); z = lambda a: (rankdata(a)-(len(a)+1)/2)/(rankdata(a).std()*len(a)**.5)
    for t in use:
        a, b = z(x[task == t]), z(y[task == t]); v.append(float(a@b)); 
        for lo in range(0, n, 2000): tot[lo:lo+2000] += b[np.argsort(rng.random((2000, len(b))), 1)]@a
    o = np.mean(v); return dict(mean=float(o), by_task=dict(zip(map(int, use), v)), p=float((1+(np.abs(tot/len(use)) >= abs(o)-1e-12).sum())/(1+n)), negative=int((np.array(v) < 0).sum()))
def eligible(task, pos, neg): return [t for t in range(10) if (pos & (task == t)).sum() >= 10 and (neg & (task == t)).sum() >= 10]
def dist(c): v = np.array([c.get(g, 0) for g in range(10)], float); return v/v.sum() if v.sum() else v

if __name__ == '__main__':
    M, keep = pa.table(); P = pa.places(keep); task = M['task']; ps = np.load(OLD/'per_sentence.npz'); assert (ps['key'] == M['key']).all(); n = len(task)
    z = np.load(O/'para_chunks.npz'); assert (z['key'] == M['key']).all(); frame = z['frame']; ref = np.load(OLD/'reference_frames.npz')['E']; emp3 = np.load(O/'empty_chunks.npz')['E']; sd = ref.reshape(-1, 7).std(0); E = z['E']
    simB = P['B'][np.arange(n), task]; nearB = pa.margins(P['B'], task)[1]; pool = ProcessPoolExecutor(3); empties = [json.loads(l) for l in open(R/'reports/default_task_20261222/episodes.jsonl', encoding='utf-8')]; empties = [e for e in empties if e['instruction'] == 'empty']
    if fake:
        rng = np.random.default_rng(3); lam = np.zeros(n)
        for t in range(10): k = task == t; lam[k] = 1-(rankdata(simB[k])-.5)/k.sum()
        lam = np.clip(lam*.9+rng.normal(0, .1, n), 0, 1); own = ref[frame, task[:, None]]; goal = {'default': emp3[frame, 0], 'nearest': ref[frame, nearB[:, None]], 'mean': ref[frame].mean(2), 'none': own}[fake]
        w = rng.random(n) if fake == 'none' else lam; E = own+(goal-own)*w[:, None, None, None]+rng.normal(0, .15 if fake != 'none' else .5, E.shape)*sd
        def one(i):
            if rng.random() > w[i]: return dict(success=True, goal_first_tick={str(task[i]): 90}, moved_m=dict.fromkeys(pa.MOVE, 0.), fixture_moved={'wooden_cabinet_1': [0, 0, 0], 'flat_stove_1': [0]})
            g = {'default': DEF if rng.random() < .75 else int(rng.integers(10)), 'nearest': int(nearB[i])}.get(fake, int(rng.integers(10))); mv = dict.fromkeys(pa.MOVE, 0.); mv[pa.MOVE[0]] = .2
            return dict(success=False, goal_first_tick={} if g == task[i] or rng.random() < .5 else {str(g): 90}, moved_m=mv, fixture_moved={'wooden_cabinet_1': [0, 0, 0], 'flat_stove_1': [0]})
        rows = {k: [one(i) for _ in range(5)] for i, k in enumerate(M['key'])}
    else: rows = pa.load()
    Y = [pa.outcome(rows[k], int(t), 3) for k, t in zip(M['key'], task)]; bad = np.array([y[0] for y in Y]); fail = np.array([y[1] for y in Y], bool); other = np.array([y[2] for y in Y], bool); perf = np.array([y[3] for y in Y]); ok = ~fail
    if not fake: assert fail.sum() == 2083 and other.sum() == 739 and (perf == DEF).sum() == 554
    first = [[min(((v, int(g)) for g, v in r['goal_first_tick'].items() if v > 0 and int(g) != t), default=(0, -1))[1] if not r['success'] else -2 for r in rows[k]] for k, t in zip(M['key'], task)]; first = np.array(first)   # -2 success, -1 nothing completed
    ndef = np.array([sum(not r['success'] and r['goal_first_tick'].get('5', 0) > 0 for r in rows[k]) for k in M['key']]); allt = list(range(10)); res = {'fake': fake, 'counts': dict(failed=int(fail.sum()), other=int(other.sum()), default=int((perf == DEF).sum()))}; variants = {}
    for vi, name in enumerate(['empty', 'do something', 'xxx']):
        C, down = close(E, ref, emp3[:, vi], frame, task, sd); e, mean = C[:, 11], C[:, 10]; oth = np.nanmax(C[:, :10], 1); lab = np.nanargmax(C[:, :10], 1); q = {}
        s1 = pool.submit(spearman, simB, e, task, allt); more = {k: pool.submit(spearman, v, e, task, allt) for k, v in ([('TF-IDF', P['A'][np.arange(n), task]), ('PRIDE', -M['pride'])] if vi == 0 else [])}; controls = {k: pool.submit(spearman, simB, v, task, allt) for k, v in ([('mean of ten', mean), ('nearest other', oth), ('own distance', down)] if vi == 0 else [])}
        g = lambda v: np.array([v[fail & (task == t)].mean() for t in allt]); a, b, c = g(e), g(mean), g(oth); q['2'] = {'empty': a.mean(), 'mean of ten': b.mean(), 'nearest other': c.mean(), 'empty-mean ci': st.boot(a-b), 'empty-nearest ci': st.boot(a-c), 'by_task': np.c_[a, b, c].tolist(), 'closest of 11 is empty': float((e > np.fmax(oth, mean))[fail].mean()), 'closest of originals+empty is empty': float((e > oth)[fail].mean()), 'closest original is task 5': float((lab == DEF)[fail & (task != DEF)].mean()), 'successes': [float(v[ok].mean()) for v in (e, mean, oth)]}
        F = {}
        for nm, pos in (('all failures', fail), ('no other task', fail & ~other), ('other task', other)):
            U = eligible(task, pos, ok); k = (pos | ok) & np.isin(task, U); y = pos[k]; S = {'empty': e, 'nearest other': oth, 'mean of ten': mean, 'own distance': down}
            F[nm] = dict(tasks=U, auc={x: st.within(v[k], y, task[k], U) for x, v in S.items()}, p=pool.submit(st.perm_auc, e[k], y, task[k], U), diff={x: pool.submit(st.perm_diff, e[k], S[x][k], y, task[k], U) for x in (('nearest other', 'mean of ten', 'own distance') if vi == 0 and nm != 'other task' else ())}, n=[int(y.sum()), int((~y).sum())])
            if nm == 'all failures' and vi == 0: F[nm]['lofo log loss'] = {lbl: float(np.mean(st.lofo(X[k], y, task[k], U)[1])) for lbl, X in (('own distance', down[:, None]), ('own + empty', np.c_[down, e]), ('own + nearest', np.c_[down, oth]), ('own + mean', np.c_[down, mean]))}
        q['1'] = s1.result(); q['1 other similarities'] = {k: v.result() for k, v in more.items()}; q['1 controls'] = {k: v.result() for k, v in controls.items()}
        for d in F.values(): d['p'] = d['p'].result()[1]; d['diff'] = {k: v.result() for k, v in d['diff'].items()}
        q['3'] = F; variants[name] = q
        if vi == 0 and not fake: np.savez(O/'scores.npz', closeness=C, own=down, simB=simB)
    res['variants'] = variants; T = [t for t in allt if t != DEF]; nt = np.isin(task, T)
    far = np.zeros(n); 
    for t in allt: k = task == t; far[k] = (rankdata(-simB[k], 'ordinal')-.5)/k.sum()          # 1 = farthest from the own instruction
    D = spearman(simB[nt], ndef[nt].astype(float), task[nt], T); D['bins'] = []
    for b in range(10):
        k = nt & (np.minimum((far*10).astype(int), 9) == b); f = first[k]; D['bins'].append(dict(n=int(k.sum()), success=float((f == -2).mean()), default=float((f == DEF).mean()), other=float(((f >= 0) & (f != DEF)).mean()), nothing=float((f == -1).mean()), similarity=float(simB[k].mean()), default_any=float(ndef[k].sum()/5/k.sum())))
    res['4'] = D
    # 5: distribution of the completed task, failed episodes with another task completed
    ef = [(e['scene'], min(((v, int(g)) for g, v in e['goal_first_tick'].items() if v > 0), default=(0, -1))[1]) for e in empties]
    si, sj = np.nonzero(first >= 0); ta, fi = task[si], first[si, sj]; near = {p: pa.margins(P[p], task)[1][si] for p in 'ABCDE'}
    def tv(ep, idx, nr):
        c = np.bincount([g for _, g in ep if g >= 0], minlength=10).astype(float); w = np.bincount(ta[idx], minlength=10)/len(idx); mix = np.zeros(10)
        for t in range(10): v = c.copy(); v[t] = 0; mix += w[t]*v/max(v.sum(), 1)
        p = np.bincount(fi[idx], minlength=10)/len(idx); q_ = np.bincount(nr[idx], minlength=10)/len(idx); return abs(p-mix).sum()/2, abs(p-q_).sum()/2, p, mix, q_
    al = np.arange(len(si)); five = {}
    for p in 'ABCDE': r = tv(ef, al, near[p]); five[p] = dict(empty=float(r[0]), nearest=float(r[1]), dist_nearest=r[4].tolist())
    rng = np.random.default_rng(0); by = [np.flatnonzero(si == s) for s in np.unique(si)]; bs = []
    for _ in range(2000):
        ep = [x for s in rng.integers(0, 10, 10) for x in ef if x[0] == s]; idx = np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]); r = tv(ep, idx, near['B']); bs.append((r[0], r[1]-r[0]))
    r = tv(ef, al, near['B']); nof = float((first[first > -2] == -1).mean()); noe = float(np.mean([g < 0 for _, g in ef])); m = lambda p, x: np.r_[p*(1-x), x]
    res['5'] = dict(places=five, episodes=len(si), empty_completed=sum(g >= 0 for _, g in ef), paraphrase=r[2].tolist(), empty=r[3].tolist(), ci_empty=np.percentile([b[0] for b in bs], [2.5, 97.5]).tolist(), ci_nearest_minus_empty=np.percentile([b[1] for b in bs], [2.5, 97.5]).tolist(), nothing_completed=dict(paraphrase=nof, empty=noe), tv_with_nothing=float(abs(m(r[2], nof)-m(r[3], noe)).sum()/2))
    k = other & (perf != DEF); six = {'n': int(k.sum())}; rng = np.random.default_rng(0)
    for p in 'ABCDE':
        mar, nr, _ = pa.margins(P[p], task); hit = nr[k] == perf[k]; tot = np.zeros(N)
        for t in np.unique(task[k]): a, b = nr[k][task[k] == t], perf[k][task[k] == t]; tot += (a[np.argsort(rng.random((N, len(a))), 1)] == b).sum(1)
        six[p] = dict(top1=float(hit.mean()), negative=float((mar[k] < 0).mean()), p=float((1+(tot >= hit.sum()).sum())/(1+N)), chance_within_task=float(tot.mean()/k.sum()), names_default=float((nr[k] == DEF).mean()), top1_default_sentences=float((nr[perf == DEF] == DEF).mean()) if (perf == DEF).any() else None)
    six['most frequent non-default per task'] = float(sum(np.bincount(perf[k & (task == t)]).max() for t in np.unique(task[k]))/k.sum()); six['destinations'] = {str(t): {str(a): int(b) for a, b in collections.Counter(perf[k & (task == t)].tolist()).most_common()} for t in np.unique(task[k])}; res['6'] = six
    # section 4: bowl first
    B = {}
    for t in (0, 2, 7, 8, 9):
        c = collections.Counter()
        for i in np.flatnonzero(task == t):
            for j, r_ in enumerate(rows[M['key'][i]]):
                if first[i, j] != -1: continue
                mv = [o for o in pa.MOVE if r_['moved_m'][o] > .03]+(['cabinet'] if any(abs(x) > .02 for x in r_['fixture_moved']['wooden_cabinet_1']) else [])+(['stove'] if abs(r_['fixture_moved']['flat_stove_1'][0]) > .1 else []); c['nothing' if not mv else mv[0] if len(mv) == 1 else 'several']+= 1; c['several with bowl'] += len(mv) > 1 and pa.MOVE[0] in mv
        B[t] = dict(c)
    res['bowl'] = B; v = variants['empty']; one = {t: {a: b for a, b in c.items() if a not in ('nothing', 'several', 'several with bowl')} for t, c in B.items()}; tot1 = sum(sum(c.values()) for c in one.values()); allb = sum(sum(b for a, b in c.items() if a != 'several with bowl') for c in B.values())
    t1 = v['1']; t2 = v['2']; t3 = v['3']; a3 = t3['all failures']; b3 = t3['no other task']
    res['rule'] = {'1 gradual': bool(t1['mean'] <= -.3 and t1['p'] < .05 and t1['negative'] >= 8), '2 empty is the target': bool(t2['empty-mean ci'][0] > 0 and t2['empty-nearest ci'][0] > 0), '3 predicts all failures': bool(a3['auc']['empty'] >= .7 and a3['p'] < .05 and b3['auc']['empty'] >= .7 and a3['diff']['nearest other'][0] > 0 and a3['diff']['nearest other'][1] < .05),
        '4 default rate rises': bool(D['mean'] < 0 and D['p'] < .05 and D['negative'] >= 6), '5 same distribution': bool(res['5']['places']['B']['empty'] <= .25 and res['5']['ci_nearest_minus_empty'][0] > 0), '6 the rest by nearest task': bool(six['B']['top1'] >= .5 and six['B']['p'] < .05),
        'bowl': dict(share_of_single=sum(c.get(pa.MOVE[0], 0) for c in one.values())/max(tot1, 1), tasks_bowl_most=int(sum(bool(c) and max(c, key=c.get) == pa.MOVE[0] for c in one.values())), single=tot1, failed_nothing_completed=allb, nothing_moved=sum(c.get('nothing', 0) for c in B.values()))}
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    if fake: print(fake, json.dumps(res['rule'], default=str), '| t1 %.2f | t2 empty %.2f mean %.2f near %.2f | t3 %s' % (t1['mean'], t2['empty'], t2['mean of ten'], t2['nearest other'], {k: round(x, 2) for k, x in a3['auc'].items()}))
    else: (O/'results.json').write_text(txt, encoding='utf-8'); print('RESULTS_WRITTEN')
