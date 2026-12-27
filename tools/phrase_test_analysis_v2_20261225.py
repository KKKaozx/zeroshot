"""Analysis of the phrase test, version 2 (docs/PHRASE_TEST_PROTOCOL_20261225_en.md with the note docs/PHRASE_TEST_NOTE_20261225_zh.md, teacher email 18). Written and frozen before any episode was run.
The main tests are those of version 1, unchanged. New: part C2 (clause before the command), the two explanations of part D per pair, and the distance covariate.
python this.py own <folder with libero_goal_*_s*>   20 models, all complete, otherwise it stops
python this.py vla <folder with state*_task*.jsonl>
python this.py selftest
Performed task: the own task if it succeeded, otherwise the first other goal that became true (goals true at the start do not count)."""
import sys, json, itertools, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R/'reports/phrase_test_20261225'; S = {q['id']: q for q in json.loads((O/'sentences_v2.json').read_text(encoding='utf-8'))}
PH = ['on top of', 'turn on the', 'open the', 'push the ... to the front of']; CONDS = ['none', 'paraphrase']; SEEDS = list(range(42, 52)); DEF = 5
WATCH = {'turn on the': 'flat_stove_1', 'open the': 'wooden_cabinet_1', 'push the ... to the front of': 'plate_1'}
MARGIN = {'own': .05, 'vla': .10}; C1, C2 = 'C action phrase', 'C2 clause first'; PAIRS_D = json.loads((O/'part_D_predictions.json').read_text(encoding='utf-8')); DIST = np.load(O/'vla_text.npz')['distance']; NEAR = .25

def performed(own, success, first): return own if success else min(((v, int(k)) for k, v in first.items() if v > 0 and int(k) != own), default=(0, -1))[1]
def signed_rank(d):
    """exact two-sided Wilcoxon signed-rank test; zeros dropped, ties share the mean rank, all sign patterns enumerated"""
    d = np.array(d, float); d = d[np.abs(d) > 1e-12]; n = len(d)
    if n == 0: return 1.
    a = np.abs(d).round(12); r = np.array([(a < x).sum()+((a == x).sum()+1)/2 for x in a]); w = np.array(list(itertools.product([-1, 1], repeat=n)))@r; return float((np.abs(w) >= abs((np.sign(d)*r).sum())-1e-9).mean())
def flip(d, n=100000, seed=20261225):
    """two-sided test that exchanges the two versions at random within each sentence pair"""
    d = np.array(d, float); rng = np.random.default_rng(seed); c = 0
    for _ in range(n//10000): c += (np.abs((rng.integers(0, 2, (10000, len(d)))*2-1)@d) >= abs(d.sum())-1e-9).sum()
    return float((c+1)/(n//10000*10000+1))
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for i, k in enumerate(o): m = max(m, min(1, (len(p)-i)*p[k])); q[k] = m
    return q.tolist()
def main_part(ph): return 'A place phrase' if ph == 'on top of' else C1
def rate(E, f, ok): v = [f(e) for e in E if ok(e)]; return float(np.mean(v)) if v else None
hit = lambda e: e['did'] in S[e['id']]['predicted']
def pairs(E, ph, a='owned', b='control', part=None):
    """mean over states of the predicted destination, per (task, carrier): version a minus version b"""
    part = part or main_part(ph); g = collections.defaultdict(list)
    for e in E:
        q = S[e['id']]
        if q['part'] == part and q['phrase'] == ph and q['version'] in (a, b): g[q['task'], q['carrier'], q['version']].append(hit(e))
    k = sorted({x[:2] for x in g}); return k, np.array([[np.mean(g[(*x, a)]), np.mean(g[(*x, b)])] for x in k])
def adjusted(y, x, n=20000, seed=20261225):
    """difference at equal distance: intercept of (difference in default rate) on (difference in distance); two-sided Freedman-Lane test that flips the signs of the residuals of the model without intercept"""
    y, x = np.array(y, float), np.array(x, float); X = np.c_[np.ones(len(x)), x]; H = np.linalg.pinv(X); a, b = H@y; b0 = (x@y)/(x@x); e = y-b0*x; f = np.random.default_rng(seed).integers(0, 2, (n, len(y)))*2-1; A = (f*e+b0*x)@H[0]
    return dict(difference_at_equal_distance=float(a), slope=float(b), p=float((1+(np.abs(A) >= abs(a)-1e-12).sum())/(1+n)))
def clause_first(units, m, test):
    """secondary: phrase effect with the clause first, and the effect of the position. units = list of episode lists (seeds), or one list (VLA-Adapter, unit = sentence pair)"""
    out = {}; one = len(units) == 1
    D = {ph: {p: ([a-b for a, b in pairs(units[0], ph, part=p)[1]] if one else [float(np.subtract(*pairs(E, ph, part=p)[1].mean(0))) for E in units]) for p in (C1, C2)} for ph in PH[1:]}; p1 = [test(D[ph][C2]) for ph in PH[1:]]
    for ph, a, h in zip(PH[1:], p1, holm(p1)):
        d = float(np.mean(D[ph][C2])); z = np.subtract(D[ph][C2], D[ph][C1]); base = {}
        for p in (C1, C2):      # both versions against the plain sentence of the same task and opening, on the same states: does the clause as a whole move the policy to the predicted task?
            for v in ('owned', 'control'):
                x = []
                for E in units:
                    g = collections.defaultdict(list); w = collections.defaultdict(list); states = {e['state'] for e in E if S[e['id']]['part'] == C1}; dest = {(q['task'], q['carrier']): q['predicted'] for q in S.values() if q['part'] == C1 and q['phrase'] == ph}
                    for e in E:
                        q = S[e['id']]; k = (q['task'], q['carrier'])
                        if k in dest and e['state'] in states:
                            if q['part'] == p and q['phrase'] == ph and q['version'] == v: g[k].append((e['did'] in dest[k], e['ok']))
                            elif q['part'] == 'plain': w[k].append((e['did'] in dest[k], e['ok']))
                    x.append(np.mean([np.mean(g[k], 0)-np.mean(w[k], 0) for k in g], 0))
                base['%s %s' % (p.split()[0], v)] = dict(zip(('predicted_minus_plain', 'own_success_minus_plain'), map(float, np.mean(x, 0))))
        out[ph] = dict(clause_first=d, clause_after=float(np.mean(D[ph][C1])), p=a, p_holm=h, verdict=verdict(d, h, m), position=dict(difference=float(z.mean()), p=test(z)), against_plain=base)
    return out
def explanations(m, d, k):
    """part D: m[(task, carrier)] = default rate (new place, new object); two explanations, per pair fixed in part_D_predictions.json"""
    P = {(p['task'], p['carrier']): p for p in PAIRS_D}; assert set(P) == set(k) and len(k) == 30; cls = np.array([P[x]['bowl_word_explanation'] for x in k]); T = np.array([x[0] for x in k]); sm = lambda i: dict(pairs=int(i.sum()), place=float(m[i, 0].mean()), object=float(m[i, 1].mean()), difference=float(d[i].mean()), p=flip(d[i])); dx = np.array([DIST[P[x]['new_place_id']]-DIST[P[x]['new_object_id']] for x in k])
    a, b = sm(cls == 'place'), sm(cls != 'place'); w = np.where(cls == 'place', d, -d)[cls != 'equal']; pw = flip(w); eq = cls == 'equal'; total = sm(cls != 'x'); ok = lambda z: z['difference'] >= .1-1e-9 and z['p'] < .05; word = float(w.mean()) >= .1-1e-9 and pw < .05
    out = dict(agree=a, disagree=b, cream_cheese=sm(cls == 'object'), no_bowl_word_in_either=sm(eq), without_task_8=sm(T != 8), word_bowl=dict(pairs=len(w), difference=float(w.mean()), p=pw), rate_without_the_word=float(m[eq].mean()), distance=dict(mean_difference=float(dx.mean()), place_version_closer=int((dx < 0).sum()), **adjusted(d, dx), near=sm(np.abs(dx) <= NEAR)))
    out['place noun explanation'] = 'supported' if ok(total) and ok(b) else 'not supported'; out['bowl word explanation'] = 'supported' if word and out['rate_without_the_word'] < .1 else 'partly: the word matters, but the default also appears without it' if word else 'not supported'; return out
def verdict(d, p, m): return 'effect' if d >= m-1e-9 and p < .05 else 'opposite effect' if d <= -m+1e-9 and p < .05 else 'no effect'
def conclusion(v):
    e = [ph for ph in PH if v[ph] == 'effect']
    return 'general rule for this model' if len(e) >= 3 else 'only "on top of"' if e == ['on top of'] else 'no phrase has an effect' if not e else 'mixed: '+', '.join(e)+' (not covered by the table of the protocol; reported per phrase, not called general)'
def describe(E):
    o = {}
    for ph in PH:
        part = main_part(ph); is_ = lambda e, v: S[e['id']]['part'] == part and S[e['id']]['phrase'] == ph and S[e['id']]['version'] == v
        for v in ('owned', 'control')+(('control2',) if ph == 'on top of' else ()):
            c = collections.Counter(e['did'] for e in E if is_(e, v) and not e['ok']); o['%s | %s' % (ph, v)] = dict(episodes=sum(is_(e, v) for e in E), predicted=rate(E, hit, lambda e: is_(e, v)), own_success=rate(E, lambda e: e['ok'], lambda e: is_(e, v)), failed_did={str(k): n for k, n in c.most_common()},
                **({'object_of_the_predicted_task_moved': rate(E, lambda e: any(m.startswith(WATCH[ph]) for m in e['moved']), lambda e: is_(e, v))} if ph in WATCH else {}))
        k, m = pairs(E, ph); o['%s | by task' % ph] = {str(t): [float(x) for x in m[[i for i, a in enumerate(k) if a[0] == t]].mean(0)] for t in sorted({a[0] for a in k})}; o['%s | by carrier' % ph] = {str(t): [float(x) for x in m[[i for i, a in enumerate(k) if a[1] == t]].mean(0)] for t in range(5)}
    for t in (5, 8): o['reverse | task %d' % t] = {w: rate(E, lambda e: e['ok'], lambda e: S[e['id']]['task'] == t and S[e['id']]['part'] == p and S[e['id']]['version'] == v) for w, p, v in (('on top of', 'plain', 'plain'), ('on', 'B reverse', 'removed'), ('onto', 'B reverse', 'control'))}
    o['plain'] = {str(t): dict(success=rate(E, lambda e: e['ok'], lambda e: S[e['id']]['part'] == 'plain' and S[e['id']]['task'] == t)) for t in range(10)}
    return o
def own(E):
    """E[cond, seed] = list of episodes"""
    out = {}
    for c in CONDS:
        D = {ph: [pairs(E[c, s], ph)[1].mean(0) for s in SEEDS] for ph in PH}; p = [signed_rank([a-b for a, b in D[ph]]) for ph in PH]; q = holm(p); r = {}
        for ph, p1, p2 in zip(PH, p, q): d = np.array(D[ph]); m = float((d[:, 0]-d[:, 1]).mean()); r[ph] = dict(owned=float(d[:, 0].mean()), control=float(d[:, 1].mean()), difference=m, per_seed=(d[:, 0]-d[:, 1]).tolist(), p=p1, p_holm=p2, verdict=verdict(m, p2, MARGIN['own']))
        d2 = [np.subtract(*pairs(E[c, s], 'on top of', 'owned', 'control2')[1].mean(0)) for s in SEEDS]; ok = lambda s, part, v: rate(E[c, s], lambda e: e['ok'], lambda e: S[e['id']]['task'] == 5 and S[e['id']]['part'] == part and S[e['id']]['version'] == v)
        rv = [(ok(s, 'B reverse', 'removed')+ok(s, 'B reverse', 'control'))/2-ok(s, 'plain', 'plain') for s in SEEDS]
        out[c] = dict(phrases=r, conclusion=conclusion({ph: r[ph]['verdict'] for ph in PH}), second_control=dict(difference=float(np.mean(d2)), p=signed_rank(d2)), reverse_bowl_success_change=dict(difference=float(np.mean(rv)), per_seed=rv, p=signed_rank(rv)), clause_first=clause_first([E[c, s] for s in SEEDS], MARGIN['own'], signed_rank), description=describe([e for s in SEEDS for e in E[c, s]]))
    d = [out['paraphrase']['phrases'][PH[0]]['per_seed'][i]-out['none']['phrases'][PH[0]]['per_seed'][i] for i in range(10)]; out['augmentation changes on top of'] = dict(difference=float(np.mean(d)), p=signed_rank(d)); return out
def vla(E):
    r = {}; D = {ph: pairs(E, ph)[1] for ph in PH}; p = [flip(D[ph][:, 0]-D[ph][:, 1]) for ph in PH]
    for ph, p1, p2 in zip(PH, p, holm(p)): m = float((D[ph][:, 0]-D[ph][:, 1]).mean()); r[ph] = dict(pairs=len(D[ph]), owned=float(D[ph][:, 0].mean()), control=float(D[ph][:, 1].mean()), difference=m, p=p1, p_holm=p2, verdict=verdict(m, p2, MARGIN['vla']))
    g = collections.defaultdict(list); vague = {}
    for e in E:
        q = S[e['id']]
        if q['part'] == 'D new noun' and q['task'] != DEF: g[q['task'], q['carrier'], q['version']].append(e['did'] == DEF); vague[q['task'], q['carrier'], q['version']] = q['vague']
    k = sorted({x[:2] for x in g}); m = np.array([[np.mean(g[(*x, 'place')]), np.mean(g[(*x, 'object')])] for x in k]); d = m[:, 0]-m[:, 1]; clear = np.array([not vague[(*x, 'place')] and not vague[(*x, 'object')] for x in k]); p0 = flip(d)
    D_ = dict(pairs=len(k), place=float(m[:, 0].mean()), object=float(m[:, 1].mean()), difference=float(d.mean()), p=p0, verdict='supported' if d.mean() >= .1-1e-9 and p0 < .05 else 'opposite' if d.mean() <= -.1+1e-9 and p0 < .05 else 'not supported', by_task={str(t): m[[i for i, x in enumerate(k) if x[0] == t]].mean(0).tolist() for t in sorted({x[0] for x in k})},
              without_ambiguous=dict(pairs=int(clear.sum()), difference=float(d[clear].mean()), p=flip(d[clear])), plain_default=rate(E, lambda e: e['did'] == DEF, lambda e: S[e['id']]['part'] == 'plain' and S[e['id']]['task'] in {x[0] for x in k}))
    return dict(phrases=r, conclusion=conclusion({ph: r[ph]['verdict'] for ph in PH}), part_D=D_, part_D_explanations=explanations(m, d, k), clause_first=clause_first([E], MARGIN['vla'], flip), description=describe(E))
def check(E, states):
    c = collections.Counter((e['id'], e['state']) for e in E); assert set(c.values()) == {1}, 'repeated episodes'; assert set(c) == {(i, s) for i in states for s in states[i]}, 'missing or extra episodes: %d of %d' % (len(c), sum(map(len, states.values())))
def own_states(): return {i: list(range(25, 35)) if q['part'][0] in 'AB' or (q['part'] == 'plain' and q['task'] in (3, 4, 5, 7, 8)) else [25, 26, 27] for i, q in S.items() if q['part'][0] != 'D'}
def read_own(folder, task_files=range(10)):
    L = []
    for t in task_files:
        d = json.loads((folder/('task_%d.json' % t)).read_text(encoding='utf-8')); assert d['goal_check_mismatches'] == 0 and d['max_frame_diff'] == 0, (folder.name, t)
        for e in d['episodes']: q = S[e['sentence']]; assert (q['text'], q['task'], q['predicted'], q['version'], q['phrase']) == (e['instruction'], t, e['predicted'], e['version'], e['phrase']) and e['seed'] == 20261112+1000*(20+t)+e['init_state'] and e['success'] == (str(t) in e['true_at_end']); L.append(dict(id=e['sentence'], state=e['init_state'], ok=e['success'], did=performed(t, e['success'], e['first_tick']), moved=list(e['first_moved_tick'])))
    return L
def read_vla(folder):
    L = []
    for f in sorted(folder.glob('state*_task*.jsonl')):
        for l in f.read_text(encoding='utf-8').splitlines():
            e = json.loads(l); i, = e['ids']; i = int(i[1:]); q = S[i]; assert (q['text'], q['task']) == (e['text'], e['task_id']); mv = [m for m, v in e['moved_m'].items() if v > .03]+['%s:%d' % (m, k) for m, v in e['fixture_moved'].items() for k, x in enumerate(v) if x > {'wooden_cabinet_1': .02, 'flat_stove_1': .1}[m]]
            L.append(dict(id=i, state=e['state'], ok=e['success'], did=performed(e['task_id'], e['success'], e['goal_first_tick']), moved=mv))
    return L
def show(r, title):
    print('\n==', title)
    for ph, a in r['phrases'].items(): print('  %-30s owned %5.1f%%  control %5.1f%%  difference %+5.1f  p %.4f  Holm %.4f  -> %s' % (ph, 100*a['owned'], 100*a['control'], 100*a['difference'], a['p'], a['p_holm'], a['verdict']))
    print('  conclusion:', r['conclusion'])
    for ph, a in r['clause_first'].items(): print('  clause first: %-30s %+5.1f  Holm %.4f -> %s | clause after %+5.1f | position %+5.1f p %.4f | predicted task minus plain %s' % (ph, 100*a['clause_first'], a['p_holm'], a['verdict'], 100*a['clause_after'], 100*a['position']['difference'], a['position']['p'], {k: round(100*v['predicted_minus_plain'], 1) for k, v in a['against_plain'].items()}))
    for k, v in r.get('part_D_explanations', {}).items(): print('  D |', k, '|', v)
def drop(x): return float(np.mean([q['against_plain']['C2 '+w]['own_success_minus_plain']-q['against_plain']['C '+w]['own_success_minus_plain'] for q in x['clause_first'].values() for w in ('owned', 'control')]))
def score(o=None, v=None):
    P = []
    if o:
        n, a = o['none'], o['paraphrase']; e = lambda x, ph: x['phrases'][ph]['verdict'] == 'effect'; dn, da = n['phrases'][PH[0]]['difference'], a['phrases'][PH[0]]['difference']
        P += [('own: on top of has an effect', 90, e(n, PH[0])), ('own: that difference is 15-35 points', None, .15 <= dn <= .35), ('own: turn on has no effect', 80, not e(n, PH[1])), ('own: open the has no effect', 85, not e(n, PH[2])), ('own: push has no effect', 75, not e(n, PH[3])), ('own: no general rule', 90, not n['conclusion'].startswith('general')),
              ('own: bowl on cabinet succeeds less often without on top of', 85, n['reverse_bowl_success_change']['difference'] < 0), ('own: with augmentation on top of has an effect, but smaller', 75, e(a, PH[0]) and da < dn),
              ('own, new: with the clause first, no phrase has an effect', 70, not any(q['verdict'] == 'effect' for q in n['clause_first'].values())), ('own, new: own tasks succeed less often with the clause first than after', 75, drop(n) < 0)]
    if v: e = lambda ph: v['phrases'][ph]['verdict'] == 'effect'; P += [('VLA-Adapter: on top of has no effect', 60, not e(PH[0])), ('VLA-Adapter: none of the other three has an effect', 75, not any(map(e, PH[1:]))), ('VLA-Adapter: part D supported', 65, v['part_D']['verdict'] == 'supported'),
              ('VLA, new: with the clause first, no phrase has an effect', 70, not any(q['verdict'] == 'effect' for q in v['clause_first'].values())), ('VLA, new: own tasks succeed less often with the clause first than after', 85, drop(v) < 0),
              ('VLA, new: clause first, turn on: the stove task is not more than 10 points above plain, for the control', 60, v['clause_first']['turn on the']['against_plain']['C2 control']['predicted_minus_plain'] <= .1),
              ('VLA, new: place noun explanation not supported in the pairs that disagree', 90, not (v['part_D_explanations']['disagree']['difference'] >= .1-1e-9 and v['part_D_explanations']['disagree']['p'] < .05)), ('VLA, new: the word bowl matters (15 pairs)', 75, v['part_D_explanations']['bowl word explanation'] != 'not supported'),
              ('VLA, new: cream cheese again reversed', 80, v['part_D_explanations']['cream_cheese']['difference'] < 0), ('VLA, new: the default task appears in at least 10% of the episodes of pairs without the word', 50, v['part_D_explanations']['rate_without_the_word'] >= .1)]
    print('\n== predictions'); [print('  %-62s %-5s %s' % (t, '%d%%' % c if c else '', 'right' if ok else 'WRONG')) for t, c, ok in P]; return [dict(prediction=t, confidence=c, right=bool(ok)) for t, c, ok in P]
if __name__ == '__main__':
    m = sys.argv[1]
    if m in ('own', 'vla'):
        F = Path(sys.argv[2])
        if m == 'own':
            E = {(c, s): read_own(F/('libero_goal_%s_s%d' % (c, s))) for c in CONDS for s in SEEDS}; [check(e, own_states()) for e in E.values()]; r = own(E); show(r['none'], 'own policy, without augmentation (main)'); show(r['paraphrase'], 'own policy, with paraphrase augmentation'); r['predictions'] = score(o=r)
        else: E = read_vla(F); check(E, {i: range(5, 10) for i in S}); r = vla(E); show(r, 'VLA-Adapter'); print('  part D', {k: v for k, v in r['part_D'].items() if k != 'by_task'}); r['predictions'] = score(v=r)
        f = O/('results_v2_%s.json' % m); assert not f.exists(), 'results already written'; f.write_text(json.dumps(r, indent=1), encoding='utf-8'); print('saved', f)
    else:
        from scipy.stats import wilcoxon
        rng = np.random.default_rng(1)
        for n in (5, 10): x = rng.normal(.3, 1, n); assert abs(signed_rank(x)-wilcoxon(x, method='exact').pvalue) < 1e-12
        assert signed_rank([0]*10) == 1 and abs(signed_rank([1]*10)-2/1024) < 1e-12 and np.allclose(holm([.01, .04, .03, .005]), [.03, .06, .06, .02])
        assert performed(3, True, {'5': 10, '3': 20}) == 3 and performed(3, False, {'5': 90, '9': 0, '8': 40}) == 8 and performed(3, False, {'9': 0}) == -1
        def fake(states, eff, cond_seed=0, dplace=0., word=0.):
            L = []; base = np.clip(rng.normal(.45, .1), .1, .9); shift = {ph: np.clip(rng.normal(v, .05), 0, 1) if v else 0 for ph, v in eff.items()}
            for i, ss in states.items():
                q = S[i]
                for s in ss:
                    u = rng.random(); go = shift.get(q['phrase'], 0) if q['version'] == 'owned' and q['part'][0] in 'AC' else 0; dd = max(dplace if q['part'][0] == 'D' and q['version'] == 'place' else 0, word if q['part'][0] == 'D' and 'bowl' in q['text'].split() else 0)
                    did = rng.choice(q['predicted']) if u < go else DEF if q['task'] != DEF and u < go+dd else q['task'] if rng.random() < base else (rng.integers(10) if rng.random() < .05 else -1)
                    L.append(dict(id=i, state=s, ok=did == q['task'], did=int(did), moved=[]))
            return L
        A = own_states(); V = {i: range(5, 10) for i in S}; assert sum(map(len, A.values())) == 2535 and sum(map(len, V.values())) == 3525
        run = lambda eff, eff2: own({(c, s): fake(A, eff if c == 'none' else eff2) for c in CONDS for s in SEEDS})
        r = run({PH[0]: .25}, {PH[0]: .1}); show(r['none'], 'fake: only on top of, 25'); score(o=r); assert r['none']['conclusion'] == 'only "on top of"'
        r = run({p: .2 for p in PH}, {}); show(r['none'], 'fake: all four, 20'); assert r['none']['conclusion'].startswith('general') and r['paraphrase']['conclusion'].startswith('no phrase')
        k = collections.Counter(run({}, {})['none']['conclusion'] for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 15)); print('\nfake, nothing there:', dict(k))
        r = vla(fake(V, {PH[0]: .4}, dplace=.3)); show(r, 'fake VLA-Adapter: on top of 40, part D 30'); print('  part D', {a: b for a, b in r['part_D'].items() if a != 'by_task'}); score(v=r); assert r['phrases'][PH[0]]['verdict'] == 'effect' and r['part_D']['verdict'] == 'supported'
        x = r['part_D_explanations']; assert x['place noun explanation'] == 'supported' and x['bowl word explanation'] != 'supported' and x['disagree']['pairs'] == 20 and x['agree']['pairs'] == 10
        x = vla(fake(V, {}, word=.4))['part_D_explanations']; print('fake, word bowl 40:', x); assert x['place noun explanation'] == 'not supported' and x['bowl word explanation'] == 'supported'
        y = rng.normal(0, .1, (200, 30)); u = np.array([adjusted(q+.5*z, z, 500)['p'] for q in y for z in [rng.normal(-.35, .18, 30)]]); print('distance test, nothing there: false alarms %.3f' % (u < .05).mean()); assert (u < .05).mean() < .12 and abs(adjusted(.2+.5*y[0], y[0], 200)['difference_at_equal_distance']-.2) < 1e-9
        r = vla(fake(V, {})); assert r['conclusion'].startswith('no phrase') and r['part_D']['verdict'] == 'not supported'
        try: check(fake(A, {})[1:], A); raise SystemExit('incomplete data accepted')
        except AssertionError as e: print('incomplete data refused:', e)
        L = read_own(O/'smoke/libero_goal_paraphrase_s42', [3]); print('reads the real file format:', len(L), 'episodes', L[1]); print('SELFTEST OK')
