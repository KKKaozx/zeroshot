"""MiniVLA, protocol V3 section 7: secondary results. Details: reports/minivla_test_20261227/SECTION7_CHOICES.md. Fixed before any result of C, U, X was looked at.
python tools/minivla_section7_20261227.py A          classes of failure, nearest task, both nouns replaced (part A)
python tools/minivla_section7_20261227.py C          classes of failure, nearest task, earlier AUC rule (part C)
python tools/minivla_section7_20261227.py moments    towards which task the action points at the 8 saved moments
python tools/minivla_section7_20261227.py selftest   made-up data. Every other command writes its result once."""
import collections, hashlib, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R/'tools'), str(R/'tools/check_before_acting_20261227')]
import core, data as d, minivla_analysis_20261227 as ma, para_stats_20261222 as st
F = R/'reports/formal_minivla_20261227'; W = R/'reports/minivla_test_20261227'; O = R/'reports/minivla_section7_20261227'; T, LONG = ma.T, ma.LONG; SEED, MOST, MOMENTS = 20261227, 2000, (0, 20, 40, 80, 120, 180, 240, 320)
CLASSES = ('nothing', 'default task', 'same object', 'nearest task', 'another task'); SCENE = lambda t: T[t][0]; same_scene = lambda t: [g for g in sorted(T) if SCENE(g) == SCENE(t)]
def sentences(): return [q for q in json.loads((R/'reports/minivla_sentences_20261226/sentences_v3.json').read_text(encoding='utf-8')) if q['part'] in 'ABC']
def defaults(): return {s: v['default'] for s, v in json.loads((W/'defaults.json').read_text(encoding='utf-8')).items()}
def frozen():
    for l in (W/'frozen_section7.txt').read_text(encoding='utf-8').splitlines(): h, f = l.split(' *'); assert hashlib.sha256((R/f).read_bytes()).hexdigest() == h, '锁定以后被改过：'+f
def rows(part, folder=None, test=False):
    L = [json.loads(l) for l in ((folder or F)/(part+'.jsonl')).open(encoding='utf-8')]; n = dict(A=3250, B=825, C=5580, orig=155)[part]; assert test or len(L) == n == len({e['key'] for e in L}), '%s 还没有跑完：%d/%d' % (part, len(L), n); return L

# ---------- nearest task. A similarity table has one column for each of the 34 tasks; -inf = another scene
def centred(x, refs):       # cosine after subtracting the mean of the trained instructions of the scene
    x, refs = np.asarray(x, float), np.asarray(refs, float); c = refs.mean(0); u = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); return u(x-c)@u(refs-c).T
def table(S, f):            # f(sentences of one scene, goals of the scene) -> [sentences, goals]
    M = np.full((len(S), 34), -np.inf); by = collections.defaultdict(list); [by[SCENE(q['task'])].append(i) for i, q in enumerate(S)]
    for s, ix in by.items(): g = [t for t in sorted(T) if T[t][0] == s]; M[np.ix_(ix, g)] = f([S[i] for i in ix], g)
    return M
def language_table(S, z=None):
    z = z or np.load(O/'language.npz'); at = {int(i): k for k, i in enumerate(z['id'])}; X, ref = z['X'], z['refs']; return table(S, lambda L, g: centred(X[[at[q['id']] for q in L]], ref[g]))
def text_table(S):
    text = [t['text'] for t in d.mini()[0]]
    def f(L, g):
        r = [text[i] for i in g]; v = core.tfidf(r, False); return [[core.cosine(v(q['text']), v(o))+1e-6*core.cosine(core.trigram(q['text']), core.trigram(o)) for o in r] for q in L]
    return table(S, f)
def margins(M, task): i = np.arange(len(M)); o = M.copy(); o[i, task] = -np.inf; return M[i, task]-o.max(1), o.argmax(1), M[i, task]     # margin, nearest other task, own similarity

# ---------- classes of failure
def kinds(t, w, near, D):  # all classes that fit: asked task, completed task (-1 nothing), nearest other task, default task of the scene
    return ['nothing'] if w < 0 else [k for k, ok in (('default task', w == D), ('same object', T[w][1] is not None and T[w][1] == T[t][1]), ('nearest task', w == near)) if ok] or ['another task']
def boot(x, unit, f, n=2000):   # resamples whole tasks within each scene
    u = sorted(set(unit)); by = {k: [y for y, z in zip(x, unit) if z == k] for k in u}; sc = collections.defaultdict(list); [sc[SCENE(k)].append(k) for k in u]; rng = np.random.default_rng(0); r = []
    for _ in range(n): r.append(f([y for s in sc.values() for k in rng.choice(s, len(s)) for y in by[k]]))
    r = np.array([v for v in r if v is not None]); return np.percentile(r, [2.5, 97.5]).round(4).tolist() if len(r) else None
def classes(E, near, D):   # E: episodes; near: {sentence id: nearest other task}. The task that is rarely done with its own instruction (15) is left out, as in part C of the main analysis
    def one(V):
        c = collections.Counter(k[0] for _, k in V); every = collections.Counter(x for _, k in V for x in k); n = len(V); g = n-c['nothing']
        return dict(failures=n, counts={k: c[k] for k in CLASSES}, share={k: round(c[k]/max(1, n), 4) for k in CLASSES}, share_of_wrong_tasks={k: round(c[k]/max(1, g), 4) for k in CLASSES[1:]}, without_order={k: round(every[k]/max(1, n), 4) for k in CLASSES})
    V = [(e['env'], kinds(e['env'], w, near[e['id']], D[SCENE(e['env'])])) for e in E if e['env'] != 15 for w in [ma.where(e)] if w != e['env']]; r = dict(all=one(V)); r['all']['interval'] = {k: boot([x[0] == k for _, x in V], [t for t, _ in V], lambda y: float(np.mean(y))) for k in CLASSES}
    r['scenes with a default task, without its own sentences'] = one([v for v in V if D[SCENE(v[0])] is not None and v[0] != D[SCENE(v[0])]]); r['by scene'] = {s: one([v for v in V if SCENE(v[0]) == s]) for s in D}; return r
def going(E, near, D):     # where the sentences go, by whether the nearest other task is the default task; the default task's own sentences are left out
    r = {}
    for name, hit in (('nearest is not the default', False), ('nearest is the default', True)):
        V = [(t, w == t, w == D[SCENE(t)], w == near[e['id']], w < 0) for e in E for t in [e['env']] for dd in [D[SCENE(t)]] if dd is not None and t not in (dd, 15) and (near[e['id']] == dd) == hit for w in [ma.where(e)]]
        if not V: r[name] = dict(episodes=0); continue
        a = np.array([v[1:] for v in V], float); u = [v[0] for v in V]; f = a[:, 0] == 0; r[name] = dict(episodes=len(V), tasks=len(set(u)), failures=int(f.sum()), success=round(a[:, 0].mean(), 4), **{k: round(float(a[f, i].mean()), 4) if f.any() else None for i, k in ((1, 'default, of the failures'), (2, 'nearest, of the failures'), (3, 'nothing, of the failures'))})
        if not hit:
            per = [float(np.mean([(v[2]-v[3]) for v in V if v[0] == t])) for t in sorted(set(u))]; r[name]['default minus nearest, all episodes'] = dict(diff=round(float(np.mean(per)), 4), interval=boot(list(a[:, 1]-a[:, 2]), u, lambda y: float(np.mean(y))), p=ma.flip(per), tasks=len(per))
    return r
def both(E, D):            # no prediction; default task among all episodes, tasks as units
    K = {q['id']: q['kind'] for q in sentences()}; by = collections.defaultdict(lambda: ([], []))
    for e in E:
        t, s = e['env'], SCENE(e['env'])
        if s != 'K2' and D[s] is not None and t != D[s]: by[t][K[e['id']] == 'both'].append(ma.where(e) == D[s])
    u = {t: (float(np.mean(b)), float(np.mean(a))) for t, (a, b) in by.items() if a and b}; df = [x-y for x, y in u.values()]; return dict(tasks=len(u), both=float(np.mean([x for x, _ in u.values()])), one=float(np.mean([y for _, y in u.values()])), diff=float(np.mean(df)), p=ma.flip(df), by_task={str(t): [round(x, 3), round(y, 3)] for t, (x, y) in u.items()})

# ---------- the earlier decision rule (first version of 20 December, with the addendum of 21 December)
def judged(E):             # {sentence id: failed, failed with another task, task done}; three episodes, so "most" = at least two
    by = collections.defaultdict(list); [by[e['id']].append(e) for e in E]; r = {}
    for i, L in by.items():
        assert len(L) == 3; t = L[0]['env']; bad = [e for e in L if not e['goal_first_tick'].get(str(t), 0) > 0]; c = collections.Counter(); first = {}; hit = 0
        for e in bad:
            g = {int(k): v for k, v in e['goal_first_tick'].items() if v > 0 and int(k) != t}; hit += bool(g)
            for k, v in g.items(): c[k] += 1; first[k] = min(v, first.get(k, 999))
        fail = len(bad) >= 2; other = fail and hit > 0 and hit >= len(bad)/2; r[i] = fail, other, min(c, key=lambda k: (-c[k], first[k], k)) if other else -1
    return r
def rule(S, P, Y, least=5):
    """S: sentences; P: {'A' text, 'B' instruction only, 'D' fused, 'E' action: similarity table}; Y: judged()"""
    task = np.array([q['task'] for q in S]); fail, other, done = (np.array([Y[q['id']][k] for q in S]) for k in range(3)); r = dict(counts={}, eligible=[])
    for t in sorted(set(task.tolist())):
        a, b = int((other & (task == t)).sum()), int((~fail & (task == t)).sum()); r['counts'][str(t)] = [a, b]
        if a >= least and b >= least: r['eligible'].append(t)
    U = r['eligible']; r['applies'] = len(U) >= 5
    if not r['applies']: r['verdict'] = '至少五个任务的条件没有满足，不用这条规则'; return r
    k = np.isin(task, U) & (other | ~fail); y, tt = other[k], task[k]; f = np.isin(task, U) & other; m = {q: margins(M, task) for q, M in P.items()}; sc = [SCENE(t) for t in U]
    def by_scene(v):       # whole scenes are resampled
        g = collections.defaultdict(list); [g[s].append(x) for s, x in zip(sc, v)]; g = list(g.values()); rng = np.random.default_rng(0); return np.percentile([np.mean(sum((g[i] for i in rng.integers(0, len(g), len(g))), [])) for _ in range(st.N)], [2.5, 97.5]).round(4).tolist()
    auc = {q: [st.auc(-m[q][0][k][tt == t], y[tt == t]) for t in U] for q in P}; r['auc'] = {q: dict(value=float(np.mean(v)), interval_scenes=by_scene(v), p=st.perm_auc(-m[q][0][k], y, tt, U)[1]) for q, v in auc.items()}
    r['negative margin among failures with another task'] = {q: float((m[q][0][f] < 0).mean()) for q in P}; ok = {q: m[q][1][f] == done[f] for q in P}; r['names the task done'] = {q: float(v.mean()) for q, v in ok.items()}; r['failures with another task'] = int(f.sum())
    r['differences'] = {}
    for a, b in (('D', 'B'), ('D', 'E')): v, p = st.perm_diff(-m[a][0][k], -m[b][0][k], y, tt, U); r['differences'][a+'-'+b] = dict(diff=v, p=p, interval_scenes=by_scene([x-z for x, z in zip(auc[a], auc[b])]))
    r['mcnemar'] = {'B vs A': st.mcnemar(ok['B'], ok['A']), 'D vs E': st.mcnemar(ok['D'], ok['E'])}; A, N, G, X = r['auc'], r['negative margin among failures with another task'], r['names the task done'], r['differences']
    r['retrieval'] = {'AUC at B >= 0.70 and above 0.5 with p < 0.05': A['B']['value'] >= .7 and A['B']['p'] < .05, 'margin at B negative in at least half': N['B'] >= .5, 'B names the task done more often than TF-IDF': G['B'] > G['A']}
    r['late failure'] = {'margin at B positive in at least 90%': N['B'] <= .1, 'D minus B >= 0.10 with p < 0.05': X['D-B']['diff'] >= .1 and X['D-B']['p'] < .05}
    r['D better than E'] = {'whether it fails': X['D-E']['diff'] >= .05 and X['D-E']['p'] < .05, 'which task': G['D']-G['E'] >= .05 and r['mcnemar']['D vs E'][2] < .05}
    r['verdict'] = {q: all(r[q].values()) for q in ('retrieval', 'late failure')}; return r
def first_tables(S):       # D: vectors of the 7 action tokens, joined; E: action chunk; both on the same first image, averaged over the three states
    P = {q: np.full((len(S), 34), -np.inf) for q in 'DE'}; at = {q['id']: i for i, q in enumerate(S)}
    for e in range(31):
        z = np.load(O/'first'/('env%02d.npz' % e)); ix = [at[int(i)] for i in z['id']]; x = lambda k: z[k].astype(np.float64); D_, E_ = [], []
        for s in range(3): D_.append(centred(x('D')[s].reshape(len(ix), -1), x('ref_D')[s].reshape(len(z['goals']), -1))); u, r = core.directions(z['E'][s], z['ref_E'][s]); E_.append(-np.linalg.norm(u[:, None]-r[None], axis=-1))
        for q, v in (('D', D_), ('E', E_)): P[q][np.ix_(ix, z['goals'])] = np.mean(v, 0)
    assert all((np.isfinite(M).sum(1) > 1).all() for M in P.values()); return P

# ---------- saved moments
def selection(folder=None, test=False):
    """all failed episodes with another task and as many with nothing (A, B, C), at most 2,000 in total; the original instructions as control"""
    if not test: frozen(); assert (W/'check_rules_fixed.txt').exists(), '动手前检查的规则还没有固定，不能看 C 部分'
    rng = np.random.default_rng(SEED); E = [e for p in 'ABC' if not test or ((folder or F)/(p+'.jsonl')).exists() for e in rows(p, folder, test)]; g = lambda L, n: [L[i] for i in sorted(rng.permutation(len(L))[:n])]
    bad = [e for e in E if ma.where(e) != e['env']]; wrong = sorted((e for e in bad if ma.where(e) >= 0), key=lambda e: e['key']); none = sorted((e for e in bad if ma.where(e) < 0), key=lambda e: e['key']); n = min(len(wrong), MOST//2); wrong = g(wrong, n); none = g(none, n if not test else 1)
    J = [dict(key=e['key'], part=e['part'], env=e['env'], state=e['state'], texts=[e['text']], first_chunk=e['first_chunk']) for e in wrong+none]; won = collections.defaultdict(list); ok = collections.Counter(e['id'] for e in E if e['part'] == 'C' and ma.where(e) == e['env']); text = {q['id']: q for q in sentences()}
    for i in sorted(ok):
        if ok[i] == 3: won[text[i]['task']].append(text[i]['text'])
    hard = {t: g(L, 3) for t, L in sorted(won.items())}      # three other sentences that MiniVLA carried out in all three states
    return J+[dict(key=e['key'], part='orig', env=e['env'], state=e['state'], texts=hard.get(e['env'], []), first_chunk=e['first_chunk']) for e in rows('orig', folder, test)]
def points(own, empty, refs):   # {column: weight}: which action is closest to the action for the sentence; -1 = the empty instruction; equal distances share the weight
    u, r = core.directions(np.stack([own, empty]), refs); x = np.linalg.norm(np.concatenate([r, u[1:]])-u[0], axis=1); near = np.nonzero(x <= x.min()+1e-4)[0]; return {(-1 if i == len(r) else int(i)): 1/len(near) for i in near}
def look(z, own):          # own: number of the text -> one {goal: weight} for each saved moment
    c, k, g = z['chunks'], int(z['own']), z['goals'].tolist(); return {int(m): {(-1 if i < 0 else g[i]): w for i, w in points(c[j, own], c[j, k], c[j, k+1:]).items()} for j, m in enumerate(z['moments'])}
def control(L):            # L: [(task, {moment: {goal: weight}})]
    r = {}
    for m in MOMENTS: v = [x[m].get(t, 0.) for t, x in L if m in x]; r[m] = dict(n=len(v), right=round(float(np.mean(v)), 4) if v else None)
    return r
def moments(J, looks, D, E, controls):
    """J: selected failed episodes; looks: {key: look}; E: {key: episode}; controls: {name: control()}. Only moments before the wrong task was completed count"""
    use = [m for m in MOMENTS if all(c[m]['n'] >= 20 and c[m]['right'] >= .7 for c in controls.values())]; r = dict(controls=controls, interpreted=use, shares={}, turn={}); V = []
    for j in J: e = E[j['key']]; w = ma.where(e); end = e['goal_first_tick'][str(w)] if w >= 0 else 10**9; V.append((e, w, D[SCENE(e['env'])], {m: x for m, x in looks[j['key']].items() if m < end}))
    groups = {'default task done': lambda e, w, dd: w >= 0 and w == dd, 'other wrong task done': lambda e, w, dd: w >= 0 and w != dd, 'nothing done': lambda e, w, dd: w < 0}
    for name, f in groups.items():
        L = [v for v in V if f(*v[:3])]; r['shares'][name] = {}
        for m in MOMENTS:
            v = [(x[m], e['env'], w, dd) for e, w, dd, x in L if m in x]; get = lambda g: round(float(np.mean([y for y in g if y is not None])), 4) if any(y is not None for y in g) else None
            r['shares'][name][m] = dict(n=len(v), interpreted=m in use, asked=get([x.get(t, 0.) for x, t, _, _ in v]), done=get([x.get(w, 0.) if w >= 0 else None for x, _, w, _ in v]), default=get([x.get(dd, 0.) if dd is not None and dd != t else None for x, t, _, dd in v]), empty=get([x.get(-1, 0.) for x, _, _, _ in v]), chance=get([1/(len(same_scene(t))+1) for _, t, _, _ in v]))
        if name != 'nothing done':
            t = collections.Counter()
            for e, w, dd, x in L:
                a = [m for m in use if m in x]; b = [m for m in a if all(x[q].get(w, 0.) > .5 for q in a if q >= m)]; t['no interpreted moment before' if not a else 'not before the task was completed' if not b else 'from step %d' % b[0]] += 1
            r['turn'][name] = dict(t)
    P = {}
    for part in ('C', 'A', 'B'): v = [x[0].get(dd, 0.) for e, w, dd, x in V if e['part'] == part and w >= 0 and w == dd and 0 in x]; P[part] = dict(n=len(v), share=round(float(np.mean(v)), 4) if v else None)
    c = P['C']; r['prediction: at step 0 closest to the default instruction in fewer than half'] = dict(parts=P, verdict='无法判断' if 0 not in use or c['n'] < 10 else '成立' if c['share'] < .5 else '不成立'); return r

def write(name, r):
    O.mkdir(exist_ok=True); f = O/(name+'.json'); assert not f.exists(), '已经分析过：%s' % f; conv = lambda o: o.item() if hasattr(o, 'item') else str(o); f.write_text(json.dumps(r, indent=1, ensure_ascii=False, default=conv), encoding='utf-8'); print(f.read_text(encoding='utf-8'))
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'selftest': import minivla_section7_selftest_20261227 as q; q.main(); sys.exit()
    frozen(); D = defaults()
    if what in 'AC':
        assert what == 'A' or (W/'check_rules_fixed.txt').exists(), '动手前检查的规则还没有固定，不能看 C 部分'
        E = ma.load(what); S = [q for q in sentences() if q['part'] == what]; P = dict(A=text_table(S), B=language_table(S)); task = np.array([q['task'] for q in S]); near = {n: dict(zip([q['id'] for q in S], margins(P[k], task)[1].tolist())) for n, k in (('language representation', 'B'), ('TF-IDF', 'A'))}
        r = {n: dict(classes=classes(E, v, D), going=going(E, v, D)) for n, v in near.items()}
        if what == 'A': r['both nouns replaced'] = both(E, D)
        else: r['earlier rule'] = rule(S, {**P, **first_tables(S)}, judged(E))
    else:
        assert what == 'moments'; J = json.loads((O/'selection.json').read_text(encoding='utf-8')); assert J == json.loads(json.dumps(selection())), '选出的回合和现在的数据不一致'; Z = {j['key']: np.load(O/'moments'/(j['key'].replace(':', '_')+'.npz')) for j in J}
        E = {e['key']: e for p in 'ABC' for e in rows(p)}; easy, hard = [], []
        for j in J:
            if j['part'] != 'orig': continue
            z = Z[j['key']]; k = int(z['own']); easy.append((j['env'], look(z, k+1+z['goals'].tolist().index(j['env'])))); hard += [(j['env'], look(z, i)) for i in range(k)]
        B = [j for j in J if j['part'] != 'orig']; r = moments(B, {j['key']: look(Z[j['key']], 0) for j in B}, D, E, {'original instruction (protocol)': control(easy), 'other sentences that succeeded (added)': control(hard)})
    write(what, r)
