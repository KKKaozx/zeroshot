"""Frozen analysis of the training study. Usage: wording|bowl|stove <eval folder> | selftest data | selftest wording|arm <effect> <first> <last>. Protocol: docs/TRAINING_STUDY_PROTOCOL_20261225_en.md, docs/TRAINING_STUDY_NOTE_20261226_zh.md.
Performed task: with an instruction, the scene's own task if it succeeded, otherwise the first of the ten goals that became true after the start; empty instruction, the first goal that became true."""
import sys, json, itertools, collections, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[1]; SETS = ['exclusive_same', 'exclusive_own', 'shared_same', 'shared_own']; PH = {'top': 'on top of', 'M1': 'without any delay', 'M2': 'in one smooth motion'}; BOWL = (1, 3, 4, 5); PICK = (3, 4, 5)
def signed_rank(d):
    """exact two-sided Wilcoxon signed-rank test; zeros dropped, ties share the mean rank, all sign patterns enumerated"""
    d = np.array(d, float); d = d[np.abs(d) > 1e-12]; n = len(d)
    if n == 0: return 1.
    a = np.abs(d).round(12); r = np.array([(a < x).sum()+((a == x).sum()+1)/2 for x in a]); w = np.array(list(itertools.product([-1, 1], repeat=n)))@r; return float((np.abs(w) >= abs((np.sign(d)*r).sum())-1e-9).mean())
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for i, k in enumerate(o): m = max(m, min(1, (len(p)-i)*p[k])); q[k] = m
    return q.tolist()
def performed(e, own):
    first = min(((v, int(k)) for k, v in e['first_tick'].items() if v > 0), default=(0, -1))[1]; return first if e['part'] == 'empty' else own if e['success'] else first
def load(root, name, expect):
    E = []
    for t in range(10):
        d = json.loads((root/name/('task_%d.json' % t)).read_text(encoding='utf-8')); assert d['goal_check_mismatches'] == 0, (name, t); E += [dict(e, task=t, did=performed(e, t)) for e in d['episodes']]
    s = json.loads((root/name/'summary.json').read_text(encoding='utf-8')); assert s['complete'] and not s['smoke'] and len(E) == expect == len({(e['sentence'], e['init_state']) for e in E}), (name, len(E)); return E
def shortcut(E, kind):
    v = {k: [e['did'] == e['predicted'] for e in E if e['part'] == kind and e['version'] == k] for k in ('phrase', 'control')}; return float(np.mean(v['phrase'])-np.mean(v['control']))
def wording(get, seeds):
    M = {(c, s): get('goal_%s_s%d' % (c, s)) for c in SETS for s in seeds}; r = {'seeds': len(seeds), 'phrases': {}}; n10 = len(seeds) == 10
    for k, ph in PH.items():
        x = np.array([[shortcut(M[c, s], k) for c in SETS] for s in seeds]); ex, sh = x[:, :2].mean(1), x[:, 2:].mean(1); d = ex-sh
        r['phrases'][ph] = dict(per_seed_by_set=x.tolist(), exclusive=float(ex.mean()), shared=float(sh.mean()), difference=float(d.mean()), per_seed=d.tolist(), sharer_tasks=[float(np.mean([shortcut(M[c, s], k+' sharer') for s in seeds])) for c in SETS], openings=[float((x[:, 0]-x[:, 2]).mean()), float((x[:, 1]-x[:, 3]).mean())])
        if n10: r['phrases'][ph].update(p=signed_rank(d), p_exclusive_shortcut=signed_rank(ex))
    if n10:
        for a, q in zip(r['phrases'].values(), holm([a['p'] for a in r['phrases'].values()])): a['p_holm'] = q; a['supported'] = bool(a['difference'] >= .05-1e-12 and q < .05)
    else: r['go_on_to_second_step'] = bool(any(a['exclusive'] >= .05-1e-12 for a in r['phrases'].values()))
    plain = lambda E, f: float(np.mean([f(e) for e in E if e['part'] == 'plain'])); r['plain_success'] = {c: [plain(M[c, s], lambda e: e['success']) for s in seeds] for c in SETS}; r['plain_other_task'] = {c: [plain(M[c, s], lambda e: e['did'] not in (-1, e['task'])) for s in seeds] for c in SETS}
    # where does the bowl or bottle go when the shared sets go less to the predicted task (note of 26 December): performed tasks of the 'on top of' sentences
    r['top_destinations'] = {c: {t: dict(sorted(collections.Counter(e['did'] for s in seeds for e in M[c, s] if e['part'] == 'top' and e['version'] == 'phrase' and e['task'] == t).items())) for t in (4, 7)} for c in SETS}
    if n10: own = [np.mean([r['plain_success'][a+'_own'][i]-r['plain_success'][a+'_same'][i] for a in ('exclusive', 'shared')]) for i in range(10)]; r['own_minus_same_openings'] = dict(difference=float(np.mean(own)), p=signed_rank(own))
    return r
def demo_paths(): z = np.load(R/'reports/bowl_demos_20261225/demos.npz'); return np.stack([z['path'][z['task'] == t].mean(0) for t in range(10)])[:, 1:49]
def nearest_path(e, P): h = np.array(e['hand48']); assert h.shape == (49, 3); return int(np.sqrt(((P-(h[1:]-h[0]))**2).sum(-1).mean(-1)).argmin())
def arm(get, new, goals, path_goals, sign, P):
    """sign -1: share of the completions in `goals` must fall; +1: must rise"""
    T = []; paths = []
    for s in range(42, 52):
        row = []
        for n in ('libero_goal_none_s%d' % s, 'goal_%s_s%d' % (new, s)):
            E = get(n); z = [e for e in E if e['part'] == 'empty']; c = collections.Counter(e['did'] for e in z); k = sum(v for t, v in c.items() if t >= 0); o = {t: np.mean([e['success'] for e in E if e['part'] == 'original' and e['task'] == t]) for t in range(10)}
            row.append(dict(completions=k, share=sum(c[t] for t in goals)/k if k else None, by_task=[c[t] for t in range(10)], path_share=float(np.mean([nearest_path(e, P) in path_goals for e in z])), original_success=[float(o[t]) for t in range(10)]))
        T.append(row)
    use = [i for i, (a, b) in enumerate(T) if min(a['completions'], b['completions']) >= 5]; d = [T[i][1]['share']-T[i][0]['share'] for i in use]; h = [b['path_share']-a['path_share'] for a, b in T]
    r = dict(arm=new, pairs_used=len(use), difference=float(np.mean(d)) if d else None, p=signed_rank(d), per_seed=dict(zip([42+i for i in use], d)), path_difference=float(np.mean(h)), path_p=signed_rank(h), seeds=T)
    r['main'] = 'cannot be decided' if len(use) < 8 else 'supported' if sign*r['difference'] >= .1-1e-12 and r['p'] < .05 else 'not supported'; return r
def show(r): print(json.dumps(r, indent=1, ensure_ascii=False))
def main():
    if sys.argv[1] == 'selftest': return selftest()
    root = Path(sys.argv[2]); O = R/'reports/training_study_20261226'
    if sys.argv[1] == 'wording':
        done = [s for s in range(42, 52) if all((root/('goal_%s_s%d' % (c, s))/'summary.json').is_file() for c in SETS)]; assert done in (list(range(42, 47)), list(range(42, 52))), done; r = wording(lambda n: load(root, n, 1380), done)
    else: a = {'bowl': ('bowl_less', BOWL, PICK, -1), 'stove': ('stove_more', (9,), (9,), 1)}[sys.argv[1]]; r = arm(lambda n: load(root, n, 600), *a, demo_paths())
    f = O/('results_%s%s.json' % (sys.argv[1], '_%d' % r['seeds'] if sys.argv[1] == 'wording' else '')); assert not f.exists(), f; f.write_text(json.dumps(r, indent=1), encoding='utf-8'); show(r)
def selftest():
    part = sys.argv[2]; eff, lo, hi = (float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])) if part != 'data' else (0, 0, 0)
    old = json.loads((R/'reports/bowl_demos_20261225/existing_share.json').read_text())['none']; z = np.load(R/'reports/bowl_demos_20261225/demos.npz'); P = demo_paths()
    if part == 'data':
        # 1. the bowl measure on the old empty-instruction episodes gives the published per-seed values
        Q = R/'reports/ten_seed_default_20261223'
        for i, s in enumerate(range(42, 52)):
            f = [p.parent for p in Q.glob('cluster_*/**/libero_goal_none_s%d/task_9.json' % s) if 'nonsense' not in str(p)][0]; E = [dict(e, part='empty') for t in range(10) for e in json.loads((f/('task_%d.json' % t)).read_text(encoding='utf-8'))['episodes'] if e.get('kind') in ('empty', None)]
            d = [performed(e, None) for e in E]; k = sum(x >= 0 for x in d); assert (len(E), k, sum(x in BOWL for x in d)) == (old[i][0], old[i][1], old[i][3])
        print('old bowl shares reproduced for ten seeds')
        # 2. demonstrations fed in as hand paths are assigned to the right group
        g = np.array([nearest_path({'hand48': (q[:49]+[.1, .2, 1]).tolist()}, P) for q in z['path']]); ok = np.isin(g, PICK) == np.isin(z['task'], PICK); print('demonstrations: right group (three bowl tasks or not) %.0f%%, stove %.0f%%' % (100*ok.mean(), 100*(g[z['task'] == 9] == 9).mean())); assert ok.mean() > .9
        assert abs(signed_rank([1]*10)-2/1024) < 1e-12 and np.allclose(holm([.01, .04, .03, .005]), [.03, .06, .06, .02]); print('DATA OK'); return
    # 3. synthetic data: no effect -> rarely supported, large effect -> supported
    S = json.loads((R/'deployment/libero_training_study_eval_v1/study_sentences.json').read_text(encoding='utf-8'))['sentences']; W = [q for q in S if q['arm'] == 'wording']
    def fake_w(rng, eff):
        A = {(k, s): rng.uniform(0, .8) for k in PH for s in range(42, 52)}
        def get(n):
            c, s = n[5:].rsplit('_s', 1); s = int(s); E = []
            for q in W:
                k = q['part'].split()[0]; pr = .05+(A[k, s]*(1-(eff if c.startswith('shared') else 0)) if q['version'] == 'phrase' else 0); u = rng.random(len(q['states']))
                E += [dict(part=q['part'], version=q['version'], task=q['task'], predicted=q['predicted'], did=(q['predicted'] if q['predicted'] is not None else q['task']) if x < pr else -1, success=False) for x in u]
            return E
        return get
    if part == 'wording':
        c = collections.Counter({ph: 0 for ph in PH.values()})
        for i in range(lo, hi):
            for ph, a in wording(fake_w(np.random.default_rng(i), eff), range(42, 52))['phrases'].items(): c[ph] += a['supported']
        assert 'go_on_to_second_step' in wording(fake_w(np.random.default_rng(1), 0), range(42, 47)); print('wording, sharing removes %.0f%% of the shortcut: supported of %d:' % (100*eff, hi-lo), dict(c)); return
    def fake_a(rng, change):
        base = np.array([x[2] for x in old]); seeds = dict(zip(range(42, 52), base))
        def get(n):
            s = int(n[-2:]); q = seeds[s]*(1-change if n.startswith('goal_') else 1); E = []
            for i in range(500): did = -1 if rng.random() > .06 else 4 if rng.random() < q else 8; E.append(dict(part='empty', did=did, task=i % 10, success=False, hand48=(z['path'][np.flatnonzero(z['task'] == (4 if did == 4 else 8))[i % 50]][:49]).tolist()))
            return E+[dict(part='original', did=t, task=t, success=True) for t in range(10)]
        return get
    print('bowl arm, share falls by %.0f%%, of %d:' % (100*eff, hi-lo), dict(collections.Counter(arm(fake_a(np.random.default_rng(i), eff), 'bowl_less', BOWL, PICK, -1, P)['main'] for i in range(lo, hi))))
if __name__ == '__main__': main()
