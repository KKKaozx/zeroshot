"""Analysis of the clause test (docs/CLAUSE_TEST_PROTOCOL_20261227_en.md). Written and frozen before any episode was run.
python this.py run <folder with libero_goal_*_s*>   20 models, all complete, otherwise it stops
python this.py selftest
Performed task: the own task if it succeeded, otherwise the first other goal that became true (goals true at the start do not count), as in the phrase test."""
import sys, json, itertools, collections, functools
from pathlib import Path
import numpy as np
from scipy.stats import t as student
R = Path(__file__).resolve().parents[1]; O = R/'reports/clause_test_20261227'; S = {q['id']: q for q in json.loads((O/'sentences.json').read_text(encoding='utf-8'))}
CONDS = ['none', 'paraphrase']; SEEDS = list(range(42, 52)); V = ['control', 'clause', 'command']; STATES = list(range(25, 35)); GATE, MARGIN = .10, .05
PAIR = {'gate': ('command', 'control'), 'test 1': ('clause', 'control'), 'test 2': ('command', 'clause')}

def performed(own, success, first): return own if success else min(((v, int(k)) for k, v in first.items() if v > 0 and int(k) != own), default=(0, -1))[1]
@functools.lru_cache(None)
def signs(n): return np.array(list(itertools.product([-1, 1], repeat=n)))
def signed_rank(d):
    """exact two-sided Wilcoxon signed-rank test; zeros dropped, ties share the mean rank, all sign patterns enumerated"""
    d = np.array(d, float); d = d[np.abs(d) > 1e-12]; n = len(d)
    if n == 0: return 1.
    a = np.abs(d).round(12); r = np.array([(a < x).sum()+((a == x).sum()+1)/2 for x in a]); w = signs(n)@r; return float((np.abs(w) >= abs((np.sign(d)*r).sum())-1e-9).mean())
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for i, k in enumerate(o): m = max(m, min(1, (len(p)-i)*p[k])); q[k] = m
    return q.tolist()
def interval(d): d = np.array(d, float); h = student.ppf(.975, len(d)-1)*d.std(ddof=1)/len(d)**.5; return [float(d.mean()-h), float(d.mean()+h)]
def verdict(d, p, m): return 'supported' if d >= m-1e-9 and p < .05 else 'opposite' if d <= -m+1e-9 and p < .05 else 'not supported'
def mean(E, what, **k): v = [what(e) for e in E if all(S[e['id']][a] == b for a, b in k.items())]; return float(np.mean(v)) if v else None
cab = lambda e: e['did'] in S[e['id']]['predicted']; ok = lambda e: e['ok']
def compare(units, a, b, **k): d = [mean(E, cab, version=a, **k)-mean(E, cab, version=b, **k) for E in units]; return dict(first=float(np.mean([mean(E, cab, version=a, **k) for E in units])), second=float(np.mean([mean(E, cab, version=b, **k) for E in units])), difference=float(np.mean(d)), per_seed=d, interval=interval(d), p=signed_rank(d))
def conclude(r):
    if r['gate']['verdict'] != 'supported': return 'cannot be decided: the phrase in the command does not mislead the robot enough once a clause is added'
    a, b = r['test 1']['verdict'], r['test 2']['verdict']
    if 'opposite' in (a, b): return 'a significant difference in the opposite direction (test 1 %s, test 2 %s); reported as it is' % (a, b)
    return {('not supported', 'supported'): 'the place matters', ('supported', 'supported'): 'the phrase also acts in the clause, but more strongly in the command', ('supported', 'not supported'): 'the phrase acts in both places, no difference detected', ('not supported', 'not supported'): 'cannot be decided'}[a, b]
def model(units, old=None):
    """units: ten lists of episodes, one per seed. Every sentence has the same ten states, so the plain mean weights all sentences equally."""
    r = {k: compare(units, *v) for k, v in PAIR.items()}; r['gate']['verdict'] = verdict(r['gate']['difference'], r['gate']['p'], GATE)
    for k, q in zip(('test 1', 'test 2'), holm([r['test 1']['p'], r['test 2']['p']])): r[k].update(p_holm=q, verdict=verdict(r[k]['difference'], q, MARGIN))
    r['conclusion'] = conclude(r); r['clause effect'] = 'not interpreted (gate not passed)' if r['gate']['verdict'] != 'supported' else r['test 1']['verdict'] if r['test 1']['verdict'] != 'not supported' else 'disappears (upper limit below 5 points)' if r['test 1']['interval'][1] < MARGIN else 'not detected (upper limit not below 5 points)'
    r['by order'] = {o: {k: compare(units, *v, order=o) for k, v in PAIR.items()} for o in ('clause first', 'clause after')}; al = [e for E in units for e in E]
    r['by task'] = {str(t): {v: mean(al, cab, version=v, task=t) for v in V} for t in (3, 4, 7)}; r['by clause'] = {str(c): {v: mean(al, cab, version=v, carrier=c) for v in V} for c in range(5)}
    r['own success'] = {v: mean(al, ok, version=v) for v in V}; r['performed when failed'] = {v: {str(k): n for k, n in collections.Counter(e['did'] for e in al if S[e['id']]['version'] == v and not e['ok']).most_common()} for v in V}
    if old: r['without a clause (phrase test)'] = {v: dict(cabinet=float(np.mean([o[v][0] for o in old])), own=float(np.mean([o[v][1] for o in old]))) for v in ('owned', 'control')}; r['without a clause (phrase test)']['effect per seed'] = [o['owned'][0]-o['control'][0] for o in old]
    return r
def check(E): c = collections.Counter((e['id'], e['state']) for e in E); assert set(c.values()) == {1}, 'repeated episodes'; assert set(c) == {(i, s) for i in S for s in STATES}, 'missing or extra episodes: %d of %d' % (len(c), len(S)*len(STATES))
def read(folder, full=True, states=STATES):
    L = []; s = json.loads((folder/'evaluation_settings.json').read_text(encoding='utf-8')); assert not full or (not s['smoke'] and s['max_ticks'] == 300)
    if full: o = json.loads((R/'reports/phrase_test_own_20261227'/folder.name/'evaluation_settings.json').read_text(encoding='utf-8')); assert all(o[k] == s[k] for k in ('policy_sha256', 'update', 'max_ticks', 'settle_ticks', 'execute_per_sample', 'eval_texts_sha256')), ('not the model of the phrase test', folder.name)
    for t in (3, 4, 7) if full else (3,):
        d = json.loads((folder/('task_%d.json' % t)).read_text(encoding='utf-8')); assert d['goal_check_mismatches'] == 0 and d['max_frame_diff'] == 0, (folder.name, t)
        for e in d['episodes']: q = S[e['sentence']]; assert (q['text'], q['task'], q['predicted'], q['version'], q['order']) == (e['instruction'], t, e['predicted'], e['version'], e['part']) and e['seed'] == 20261112+1000*(20+t)+e['init_state'] and e['success'] == (str(t) in e['true_at_end']); L.append(dict(id=e['sentence'], state=e['init_state'], ok=e['success'], did=performed(t, e['success'], e['first_tick'])))
    return L
def read_old(name):
    g = collections.defaultdict(list)
    for t in (3, 4, 7):
        for e in json.loads((R/'reports/phrase_test_own_20261227'/name/('task_%d.json' % t)).read_text(encoding='utf-8'))['episodes']:
            if e['part'] == 'A place phrase' and e['version'] in ('owned', 'control'): g[e['version']].append((performed(t, e['success'], e['first_tick']) in e['predicted'], e['success']))
    assert {k: len(v) for k, v in g.items()} == {'owned': 150, 'control': 150}; return {k: np.mean(v, 0).tolist() for k, v in g.items()}
def score(n, a):
    P = [('the phrase in the command still misleads (gate passed)', 95, n['gate']['verdict'] == 'supported'), ('that difference is 15-40 points', None, 15 <= round(100*n['gate']['difference']) <= 40), ('test 1 is not supported', 75, n['test 1']['verdict'] != 'supported'), ('that difference is 0-5 points', None, 0 <= round(100*n['test 1']['difference']) <= 5),
         ('test 2 is supported', 90, n['test 2']['verdict'] == 'supported'), ('the clause effect can be said to disappear', 65, n['clause effect'].startswith('disappears')), ('with augmentation test 2 has the same direction', 85, a['test 2']['difference']*n['test 2']['difference'] > 0)]
    print('\n== predictions'); [print('  %-55s %-4s %s' % (t, '%d%%' % c if c else '', 'right' if x else 'WRONG')) for t, c, x in P]; return [dict(prediction=t, confidence=c, right=bool(x)) for t, c, x in P]
def show(r, title):
    print('\n==', title); line = lambda k, x: print('  %-22s %-7s %5.1f%%  %-7s %5.1f%%  difference %+5.1f [%.1f, %.1f]  p %.4f%s%s  seeds %s' % (k, PAIR[k.split(' | ')[-1]][0], 100*x['first'], PAIR[k.split(' | ')[-1]][1], 100*x['second'], 100*x['difference'], *[100*y for y in x['interval']], x['p'], '  Holm %.4f' % x['p_holm'] if 'p_holm' in x else '', '  -> '+x['verdict'] if 'verdict' in x else '', np.round(100*np.array(x['per_seed'])).astype(int).tolist()))
    [line(k, r[k]) for k in PAIR]; print('  conclusion:', r['conclusion'], '| clause effect:', r['clause effect']); [line(o.split()[1]+' | '+k, x) for o, g in r['by order'].items() for k, x in g.items()]
    for k in ('by task', 'by clause', 'own success', 'performed when failed', 'without a clause (phrase test)'):
        if k in r: print('  %s: %s' % (k, r[k]))
if __name__ == '__main__':
    if sys.argv[1] == 'run':
        F = Path(sys.argv[2]); f = O/'results.json'; assert not f.exists(), 'results already written'; E = {(c, s): read(F/('libero_goal_%s_s%d' % (c, s))) for c in CONDS for s in SEEDS}; [check(e) for e in E.values()]
        r = {c: model([E[c, s] for s in SEEDS], [read_old('libero_goal_%s_s%d' % (c, s)) for s in SEEDS]) for c in CONDS}; show(r['none'], 'without augmentation (main)'); show(r['paraphrase'], 'with paraphrase augmentation (secondary)'); r['predictions'] = score(r['none'], r['paraphrase']); f.write_text(json.dumps(r, indent=1), encoding='utf-8'); print('saved', f)
    else:
        from scipy.stats import wilcoxon
        rng = np.random.default_rng(7); x = rng.normal(.3, 1, 10); assert abs(signed_rank(x)-wilcoxon(x, method='exact').pvalue) < 1e-12 and signed_rank([0]*10) == 1 and np.allclose(holm([.01, .04]), [.02, .04]) and np.allclose(holm([.04, .01]), [.04, .02])
        assert performed(3, True, {'5': 10, '3': 20}) == 3 and performed(3, False, {'5': 90, '9': 0, '8': 40}) == 8 and performed(3, False, {'9': 0}) == -1
        spread = np.array([14.7, 22., 40.7, 40.7, 60., 4., 54., 10.7, 56.7, 48.7]); spread /= spread.mean()      # between seeds, as measured in the phrase test
        def fake(eff):
            U = []
            for k in rng.choice(spread, 10):
                p = {v: float(np.clip(.01+eff.get(v, 0)*k, 0, 1)) for v in V}; L = []
                for i, q in S.items():
                    for s in STATES: did = q['predicted'][0] if rng.random() < p[q['version']] else q['task'] if rng.random() < .35 else -1; L.append(dict(id=i, state=s, ok=did == q['task'], did=did))
                U.append(L)
            return U
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; C = {}
        for name, eff in (('place matters', dict(command=.35)), ('both, more in the command', dict(command=.40, clause=.15)), ('both alike', dict(command=.35, clause=.35)), ('nothing', {}), ('clause alone destroys the effect', dict(command=.03)), ('opposite', dict(command=.15, clause=.45))):
            u = [model(fake(eff)) for _ in range(n)]; C[name] = u; print('%-34s' % name, dict(collections.Counter(r['conclusion'][:60] for r in u)), '|', dict(collections.Counter(r['clause effect'][:12] for r in u)))
        most = lambda k, w: sum(r['conclusion'].startswith(w) for r in C[k]) >= .8*n
        assert most('place matters', 'the place') and most('both, more in the command', 'the phrase also') and most('nothing', 'cannot') and most('clause alone destroys the effect', 'cannot') and not any(r['conclusion'].startswith('the place') for r in C['both alike']) and sum('opposite' in r['conclusion'] for r in C['opposite']) >= .5*n
        show(C['place matters'][0], 'fake: place matters'); score(C['place matters'][0], C['both alike'][0]); E = fake({})[0]; check(E)
        try: check(E[1:]); raise SystemExit('incomplete data accepted')
        except AssertionError as e: print('incomplete data refused:', e)
        o = read_old('libero_goal_none_s42'); print('old data without a clause, seed 42:', o); assert abs(o['owned'][0]-o['control'][0]-.147) < .001
        g = O/'smoke/libero_goal_paraphrase_s42'
        if (g/'task_3.json').exists(): L = read(g, full=False); print('reads the real file format:', len(L), 'episodes', L[0]); print('SELFTEST OK')
        else: print('selftest OK, without the real file format')
