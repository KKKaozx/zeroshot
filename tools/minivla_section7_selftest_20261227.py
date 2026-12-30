"""Self-test of tools/minivla_section7_20261227.py: only made-up episodes, similarities and actions."""
import collections, sys
import numpy as np
import minivla_section7_20261227 as s7, minivla_analysis_20261227 as ma
T, SCENE = s7.T, s7.SCENE; DEF = {'K2': None, 'K4': 7, 'K5': 12, 'K9': 20, 'L2': 23, 'L3': None}
def hand():         # cases worked out by hand
    k = s7.kinds; assert k(8, -1, 7, 7) == ['nothing']; assert k(8, 7, 7, 7) == ['default task', 'same object', 'nearest task']; assert k(10, 7, 8, 7) == ['default task']; assert k(10, 9, 8, 7) == ['same object']; assert k(8, 10, 10, 7) == ['nearest task']; assert k(8, 10, 9, 7) == ['another task']; assert k(6, 32, 7, 7) == ['another task']
    r = np.random.default_rng(0).normal(size=(4, 8, 7)); p = s7.points; assert p(r[2], r[0]+r[1]-r[3], r) == {2: 1.}; assert p(r[1]+.01, r[1]+.01, r) == {-1: 1.}
    q = r.copy(); q[3] = q[2]; assert p(q[2], r[0]-r[1], q) == {2: .5, 3: .5}; assert sum(p(r[0], r[0], np.stack([r[0]]*4)).values()) == 1 and len(p(r[0], r[0], np.stack([r[0]]*4))) == 5      # nothing to tell apart: the weight is shared
    M = np.array([[.9, .2, .5], [.1, .8, .3]]); a, b, _ = s7.margins(M, np.array([0, 2])); assert np.allclose(a, [.4, -.5]) and b.tolist() == [2, 1]
    e = lambda s, g: dict(id=5, env=8, state=s, goal_first_tick=g); y = s7.judged([e(0, {'7': 50}), e(1, {'10': 40, '7': 90}), e(2, {'8': 30, '7': 10})])[5]; assert y == (True, True, 7), y; assert s7.judged([e(0, {}), e(1, {'8': 0}), e(2, {'7': 3})])[5] == (True, False, -1); assert s7.judged([e(0, {'8': 4}), e(1, {'8': 9}), e(2, {'7': 3})])[5][0] == False
    print('例子（手算）全部相同')
def sims(S, rng, own=1.): M = s7.table(S, lambda L, g: rng.normal(size=(len(L), len(g)))); i = np.arange(len(S)); M[i, [q['task'] for q in S]] += own; return M
def rules(kind, n):
    S = [q for q in s7.sentences() if q['part'] == 'C']; task = np.array([q['task'] for q in S]); i = np.arange(len(S))
    for _ in (0,):
        c = collections.Counter()
        for seed in range(n):
            rng = np.random.default_rng(seed); B = sims(S, rng, 1.5); D = sims(S, rng, 1.5) if kind != 'late' else B.copy()
            if kind == 'late': B = B+0; B[i, task] = np.where(np.isfinite(B), B, -9).max(1)+.3+.2*rng.random(len(S)); D = sims(S, rng, 1.5)
            P = dict(A=sims(S, rng, 1.5), B=B, D=D, E=D+np.where(np.isfinite(D), rng.normal(size=D.shape), 0)); m, near, _ = s7.margins({'retrieval': B, 'late': D, 'none': sims(S, rng, 1.5)}[kind], task); E = []
            for q, a, w in zip(S, m, near): p = 1/(1+np.exp(4*a)); E += [dict(id=q['id'], env=q['task'], state=s, goal_first_tick={} if u < p*.3 else {str(w): 60} if u < p else {str(q['task']): 90}) for s, u in enumerate(rng.random(3))]
            r = s7.rule(S, P, s7.judged(E)); assert r['applies'], r['counts']; c.update(k for k, v in r['verdict'].items() if v); c['D better than E'] += any(r['D better than E'].values())
        print('AUC 规则，编的原因是 %-9s：' % kind, {k: '%d/%d' % (c[k], n) for k in ('retrieval', 'late failure', 'D better than E')})
def classes():
    rng = np.random.default_rng(3); E = ma.fake('C', rng, DEF, .6, False); S = [q for q in s7.sentences() if q['part'] == 'C']; task = np.array([q['task'] for q in S]); M = s7.text_table(S); near = dict(zip([q['id'] for q in S], s7.margins(M, task)[1].tolist())); r = s7.classes(E, near, DEF)
    c = collections.Counter()        # counted again in another way
    for e in E:
        t = e['env']; g = [int(k) for k, v in e['goal_first_tick'].items() if v > 0]
        if t == 15 or t in g: continue
        w = g[0] if g else None; c['nothing' if w is None else 'default task' if w == DEF[SCENE(t)] else 'same object' if T[w][1] and T[w][1] == T[t][1] else 'nearest task' if w == near[e['id']] else 'another task'] += 1
    assert {k: c[k] for k in s7.CLASSES} == r['all']['counts'] and sum(x['failures'] for x in r['by scene'].values()) == r['all']['failures']; print('五类失败：两种数法相同', r['all']['counts'])
    g = s7.going(E, near, DEF); print('最近的不是默认任务：', g['nearest is not the default']['default minus nearest, all episodes'])
    E = ma.fake('A', rng, DEF, .6, True); b = s7.both(E, DEF); print('两个名词都换减去只换一个：%.3f，p %.4f，%d 个任务' % (b['diff'], b['p'], b['tasks']))
def saved_moments():
    rng = np.random.default_rng(5); ref = {s: rng.normal(size=(8, len([t for t in T if T[t][0] == s]), 8, 7)) for s in DEF}; J, L, E, ctl = [], {}, {}, []
    for bad_start in (False, True):
        J, L, E, ctl = [], {}, {}, []
        def z(t, plan):          # plan: goal the action points to at each moment
            s = SCENE(t); g = s7.same_scene(t); c = [np.concatenate([[ref[s][j][g.index(p)]+.3*rng.normal(size=(8, 7))], [ref[s][j].mean(0)+3*rng.normal(size=(8, 7))], ref[s][j]]) for j, p in enumerate(plan)]; return dict(moments=np.array(s7.MOMENTS[:len(plan)]), chunks=np.array(c), goals=np.array(g), own=1)
        for t in range(31):
            for k in range(5): g = s7.same_scene(t); ctl.append((t, s7.look(z(t, [g[rng.integers(len(g))] if bad_start and j == 0 else t for j in range(8)]), 0)))
        for n in range(300):     # points to the asked task until step 40, then to the default task, completed at step 200
            t = int(rng.choice([x for x in range(31) if DEF[SCENE(x)] not in (None, x)])); w = DEF[SCENE(t)] if n < 200 else -1; key = 'C:%d:%d:0' % (n, t); J.append(dict(key=key)); E[key] = dict(key=key, part='C', env=t, goal_first_tick={str(w): 200} if w >= 0 else {}); L[key] = s7.look(z(t, [t]*3+[w if w >= 0 else t]*5), 0)
        c = s7.control(ctl); r = s7.moments(J, L, DEF, E, dict(a=c, b=c)); x = r['shares']['default task done']
        assert x[180]['n'] == 200 and x[240]['n'] == 0, x; assert r['interpreted'] == list(s7.MOMENTS[bad_start:]); print('对照在第 0 步%s：' % ('认不出' if bad_start else '认得出'), {m: v['right'] for m, v in c.items()}, r['turn'], r['prediction: at step 0 closest to the default instruction in fewer than half'])
        assert r['turn']['default task done'].get('from step 80', 0) > 190
def main():     # selftest basic | retrieval | late | none [number of seeds]; can run at the same time
    w = sys.argv[2]
    if w == 'basic': hand(); classes(); saved_moments()
    else: rules(w, int(sys.argv[3]))
    print('SELF_TEST_OK', w)
