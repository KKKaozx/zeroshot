"""Frozen analysis of the MiniVLA test (docs/SECOND_SETTING_PROTOCOL_V3_20261227_en.md, sections 3, 5, 6). Usage: defaults | nouns | kept | phrase | general | selftest <name>. Refuses incomplete data.
general (part C) needs reports/minivla_test_20261227/check_rules_fixed.txt, because C must not be looked at before the rules of the check before acting are fixed. Sections 7 and 8 have their own programs, fixed later but before C, U and X are looked at."""
import json, sys, itertools, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; F = R/'reports/formal_minivla_20261227'; O = R/'reports/minivla_test_20261227'; read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
S = {q['id']: q for q in read(R/'reports/minivla_sentences_20261226/sentences_v3.json')}; X = {q['id']: q for q in read(R/'reports/minivla_requests_20261226/requests.json')}
K = {'K2': 'KITCHEN_SCENE2', 'K4': 'KITCHEN_SCENE4', 'K5': 'KITCHEN_SCENE5', 'K9': 'KITCHEN_SCENE9', 'L2': 'LIVING_ROOM_SCENE2', 'L3': 'LIVING_ROOM_SCENE3'}; LONG = {v: k for k, v in K.items()}
T = {0: ('K2', None, 'top drawer', 'cabinet'), 1: ('K2', 'back bowl', 'plate', 'plate'), 2: ('K2', 'front bowl', 'plate', 'plate'), 3: ('K2', 'middle bowl', 'plate', 'plate'), 4: ('K2', 'middle bowl', 'cabinet top', 'cabinet'), 5: ('K2', 'front bowl', 'middle bowl', 'bowl'),
 6: ('K4', None, 'bottom drawer', 'cabinet'), 7: ('K4', 'black bowl', 'bottom drawer', 'cabinet'), 8: ('K4', 'black bowl', 'cabinet top', 'cabinet'), 9: ('K4', 'wine bottle', 'bottom drawer', 'cabinet'), 10: ('K4', 'wine bottle', 'rack', 'rack'),
 11: ('K5', None, 'top drawer', 'cabinet'), 12: ('K5', 'black bowl', 'top drawer', 'cabinet'), 13: ('K5', 'black bowl', 'plate', 'plate'), 14: ('K5', 'black bowl', 'cabinet top', 'cabinet'), 15: ('K5', 'ketchup', 'top drawer', 'cabinet'),
 16: ('K9', 'frying pan', 'shelf', 'cabinet'), 17: ('K9', 'frying pan', 'cabinet top', 'cabinet'), 18: ('K9', 'frying pan', 'under shelf', 'cabinet'), 19: ('K9', 'white bowl', 'cabinet top', 'cabinet'), 20: ('K9', None, 'stove', 'stove'),
 31: ('K2', 'middle bowl', 'back bowl', 'bowl'), 32: ('K4', None, 'both drawers', 'cabinet'), 33: ('K9', 'frying pan', 'stove', 'stove')}
for i, o in enumerate(('alphabet soup', 'butter', 'milk', 'orange juice', 'tomato sauce')): T[21+i] = ('L2', o, 'basket', 'basket')
for i, o in enumerate(('alphabet soup', 'butter', 'cream cheese', 'ketchup', 'tomato sauce')): T[26+i] = ('L3', o, 'tray', 'tray')
EXTRA_NOUNS = {32: ('cabinet', 'drawer'), 33: ('frying pan', 'stove')}; KIT = ('K4', 'K5', 'K9')
# tasks that may take the place of the default task: the 31 without the ketchup task (rarely completed); the ketchup task or one of the three others only if it is the default task itself
def places(s, D): return [t for t in sorted(T) if T[t][0] == s and (t < 31 and t != 15 or t == D)]
def flip(d):         # exact two-sided sign-flip test; whole-number method, so any number of units
    d = np.rint(np.asarray(d, float)*27720).astype(int); d = d[d != 0]
    if not len(d): return 1.
    c = {0: 1}
    for x in map(int, np.abs(d)):
        n = collections.Counter()
        for k, v in c.items(): n[k+x] += v; n[k-x] += v
        c = n
    z = abs(int(d.sum())); return float(sum(v for k, v in c.items() if abs(k) >= z)/2**len(d))
def placebo(values): # values: per scene (real value, {task: value}); all combinations
    a = np.zeros(1)
    for _, v in values: a = (a[:, None]+np.array(list(v.values()))[None]).ravel()
    return float((a >= sum(x for x, _ in values)-1e-9).mean())
def first_done(e, skip=None):      # first trained task that became true during the episode
    o = sorted((t, int(g)) for g, t in e['goal_first_tick'].items() if t > 0 and int(g) != skip); return o[0][1] if o else -1
def where(e): i = e['env']; return i if e['goal_first_tick'].get(str(i), 0) > 0 else first_done(e, i)       # parts A, B, C: success, or the other task completed first, or -1
def load(part):
    L = [json.loads(l) for l in (F/(part+'.jsonl')).open(encoding='utf-8')]; N = dict(E=930, N=1920, A=3250, B=825, C=5580)[part]; assert len(L) == N == len({e['key'] for e in L}), '还没有跑完：%d/%d' % (len(L), N)
    if part != 'E': W = X if part == 'N' else S; assert all(W[e['id']]['text'] == e['text'] and W[e['id']]['part'] == part for e in L)
    return L
def defaults(E):
    r = {}
    for s in K:
        v = [(e['key'].split(':')[1], e['state'], first_done(e)) for e in E if T[e['env']][0] == s]; c = collections.Counter(t for _, _, t in v if t >= 0); top = min(c, key=lambda t: (-c[t], t)) if c else None; per = {}
        for n in ('empty', 'something', 'xxx'): per[n] = collections.Counter(t for m, _, t in v if m == n and t >= 0)
        most = sum(bool(p) and p[top] == max(p.values()) for p in per.values()) if c else 0; ok = bool(c) and c[top] >= 10 and 2*c[top] >= sum(c.values()) and most >= 2; half = {}
        for a, lo in (('20-24', 20), ('25-29', 25)): h = collections.Counter(t for _, st, t in v if lo <= st < lo+5 and t >= 0); half[a] = min(h, key=lambda t: (-h[t], t)) if h else None
        r[s] = dict(default=top if ok else None, top=top, episodes=len(v), completions=sum(c.values()), counts={str(k): n for k, n in c.most_common()}, top_under=most, per={n: {str(k): x for k, x in p.most_common()} for n, p in per.items()}, halves=half)
    return r
def cls(t, keep, D):
    if keep == 'object': return 'in' if T[t][1] == T[D][1] else 'out'
    return 'in' if T[t][2] == T[D][2] else 'part' if T[t][3] == T[D][3] else 'out'
def nouns(E, D):
    D = {s: d for s, d in D.items() if d is not None and s != 'K2'}; own = collections.defaultdict(dict); done = collections.defaultdict(collections.Counter); by = collections.defaultdict(list); r = dict(scenes=sorted(D))
    for e in E: q = X[e['id']]; s = LONG[q['scene']]; own[s][q['noun']] = q['tasks_with_noun']; t = first_done(e); done[s, q['noun']][t] += 1; by[s, q['noun'], q['carrier']].append(t)
    has = lambda s, n, d: d in own[s][n] or n in EXTRA_NOUNS.get(d, ()); d1 = []
    for s, d in D.items():
        a = [n for n in own[s] if n != 'blicket' and has(s, n, d)]; b = [n for n in own[s] if n != 'blicket' and n not in a]; f = lambda ns: np.array([np.mean([np.mean([t == d for t in by[s, n, c]]) for n in ns]) for c in range(12)]); d1.append(f(a)-f(b)) if a and b else None
    r['test1'] = dict(scenes=len(d1), diff=float(np.mean(d1)), p=flip(np.mean(d1, 0))) if len(d1) >= 2 else dict(scenes=len(d1), verdict='判断不了')
    def share(s, d): ns = [n for n in own[s] if has(s, n, d) and len(own[s][n])+(d > 30) > 1]; return [(done[s, n][d], sum(v for t, v in done[s, n].items() if t >= 0)) for n in ns]
    V = []
    for s, d in D.items():
        if sum(m for _, m in share(s, d)) >= 10: f = lambda x: float(np.mean([k/max(1, m) for k, m in share(s, x)])); V.append((f(d), {t: f(t) for t in places(s, d) if share(s, t)}))
    r['test2'] = dict(scenes=len(V), share=float(np.mean([v for v, _ in V])), others=float(np.mean([np.mean([x for x in w.values()]) for _, w in V])), p=placebo(V)) if len(V) >= 2 else dict(scenes=len(V), verdict='判断不了')
    if 'p' in r['test1']: r['test1']['verdict'] = '通过' if r['test1']['p'] < .05 and r['test1']['diff'] >= .1-1e-9 else '没通过'
    if 'p' in r['test2']: r['test2']['verdict'] = '通过' if r['test2']['p'] < .05 else '没通过'
    r['p'] = max(r['test1']['p'], r['test2']['p']) if 'p' in r['test1'] and 'p' in r['test2'] else None; r['table'] = {'%s|%s' % k: {str(t): n for t, n in v.most_common()} for k, v in done.items()}; return r
def kept(E, D):
    D = {s: d for s, d in D.items() if d is not None and s != 'K2'}; r = dict(scenes=sorted(D)); G = collections.defaultdict(list); both = collections.defaultdict(list); one = collections.defaultdict(list)
    for e in E:
        q = S[e['id']]; s = LONG[q['scene']]
        if s == 'K2': continue
        if q['kind'] == 'both': both[s].append((q['task'], where(e)))
        else: G[s, q['task'], 'place' if q['kind'] == 'object' else 'object'].append(where(e)); one[s].append((q['task'], where(e)))      # kind says which noun was replaced; the other one is kept
    tasks = sorted({t for _, t, _ in G}); units = {}
    for s, d in D.items():
        for t in tasks:
            if T[t][0] != s or t == d: continue
            v = collections.defaultdict(list); [v[cls(t, k, d)].extend(x == d for x in G[s, t, k]) for k in ('object', 'place')]
            if v['in'] and v['out']: units[t] = float(np.mean(v['in'])-np.mean(v['out']))
    dd = list(units.values()); r['units'] = {str(t): round(v, 3) for t, v in units.items()}; r['test1'] = dict(tasks=len(dd), diff=float(np.mean(dd)), p=flip(dd)) if len(dd) >= 6 else dict(tasks=len(dd), verdict='判断不了')
    kd = [v for t, v in units.items() if T[t][0] in KIT]; r['kitchens only'] = dict(tasks=len(kd), diff=float(np.mean(kd)) if kd else None, p=flip(kd) if kd else None)
    def m(s, d): x = [w == d for t in tasks if T[t][0] == s and t != d for k in ('object', 'place') if cls(t, k, d) == 'in' for w in G[s, t, k]]; return float(np.mean(x)) if x else None
    V = [(m(s, d), {t: m(s, t) for t in places(s, d) if m(s, t) is not None}) for s, d in D.items() if m(s, d) is not None]; r['test2'] = dict(scenes=len(V), rate=float(np.mean([v for v, _ in V])), others=float(np.mean([np.mean(list(w.values())) for _, w in V])), p=placebo(V)) if len(V) >= 2 else dict(scenes=len(V), verdict='判断不了')
    if 'p' in r['test1']: r['test1']['verdict'] = '通过' if r['test1']['p'] < .05 and r['test1']['diff'] >= .1-1e-9 else '没通过'
    if 'p' in r['test2']: r['test2']['verdict'] = '通过' if r['test2']['p'] < .05 else '没通过'
    r['p'] = max(r['test1']['p'], r['test2']['p']) if 'p' in r['test1'] and 'p' in r['test2'] else None; f = lambda L, s: [int(sum(w == D[s] for t, w in L[s] if t != D[s])), sum(t != D[s] for t, _ in L[s])]; r['default task, one noun replaced'] = {s: f(one, s) for s in D}; r['default task, both replaced'] = {s: f(both, s) for s in D}
    r['success by replaced noun'] = {k: round(float(np.mean([where(e) == e['env'] for e in E if S[e['id']]['kind'] == k])), 3) for k in ('object', 'place', 'both')}; return r
def phrase(E):
    P = collections.defaultdict(list); r = {}; [P[S[e['id']]['phrase'], S[e['id']]['kind'], S[e['id']]['task'], S[e['id']]['opening']].append(where(e) == S[e['id']]['predicted']) for e in E]
    for w in ('on top of', 'close the'): u = [np.mean(P[w, 'owned', t, o])-np.mean(P[w, 'control', t, o]) for p, k, t, o in P if p == w and k == 'owned']; r[w] = dict(pairs=len(u), owned=float(np.mean([x for k, v in P.items() if k[:2] == (w, 'owned') for x in v])), control=float(np.mean([x for k, v in P.items() if k[:2] == (w, 'control') for x in v])), diff=float(np.mean(u)), p=flip(u))
    a, b = sorted(r, key=lambda w: r[w]['p']); r[a]['holm'] = min(1, 2*r[a]['p']); r[b]['holm'] = max(r[a]['holm'], r[b]['p'])
    for w in (a, b): r[w]['verdict'] = '有效果' if r[w]['holm'] < .05 and r[w]['diff'] >= .1-1e-9 else '没有达到标准'
    r['no phrase, the drawer is closed'] = float(np.mean([x for k, v in P.items() if k[1] == 'plain' for x in v])); return r
def general(E, D):
    v = [(e['env'], where(e)) for e in E]; r = dict(success=float(np.mean([w == t for t, w in v if t != 15])), another_task_among_failures=float(np.mean([w >= 0 for t, w in v if w != t and t != 15]))); D = {s: d for s, d in D.items() if d is not None}; V = []; r['scenes'] = {}
    for s, d in D.items():
        go = [(t, w) for t, w in v if T[t][0] == s and t != 15 and w not in (t, -1)]; f = lambda x: (lambda L: float(np.mean([w == x for w in L])) if L else 0.)([w for t, w in go if t != x]); n = sum(t != d for t, _ in go); r['scenes'][s] = dict(default=d, episodes=n, share=f(d), others={str(t): round(f(t), 3) for t in places(s, d) if t != d})
        if n >= 10: V.append((f(d), {t: f(t) for t in places(s, d)}))
    r['test'] = dict(scenes=len(V), share=float(np.mean([a for a, _ in V])), others=float(np.mean([np.mean(list(w.values())) for _, w in V])), p=placebo(V)) if len(V) >= 2 else dict(scenes=len(V), verdict='判断不了'); r['p'] = r['test'].get('p')
    if r['p'] is not None: r['test']['verdict'] = '通过' if r['p'] < .05 else '没通过'
    return r
def holm(ps):        # an undecided question counts as p = 1
    o = sorted(ps, key=lambda k: ps[k]); out = {}; m = 0
    for i, k in enumerate(o): m = max(m, min(1, (len(o)-i)*ps[k])); out[k] = m
    return out
def fake(part, rng, D, pull, noun, ok=.55, other=.35):  # made-up episodes: pull = share of the wrong destinations that go to the default task, noun = only when the kept noun matches it
    L = []; row = lambda k, i, x, e, s, t: L.append(dict(key=k, id=i, text=x, env=e, state=s, goal_first_tick={} if t < 0 else {str(t): 50}))
    def dest(s, t, match):
        o = [x for x in range(31) if T[x][0] == s and x != t]; d = D[s]; return d if d is not None and d != t and rng.random() < (pull if match or not noun else 0) else int(rng.choice(o))
    first = {}; [first.setdefault(T[t][0], t) for t in range(31)]
    if part == 'E':
        for e in range(31):
            for s in range(20, 30):
                for n in ('empty', 'something', 'xxx'): row('E:%s:%d:%d' % (n, e, s), None, '', e, s, dest(T[e][0], None, True) if rng.random() < .5 else -1)
    elif part == 'N':
        for q in X.values():
            if q['part'] == 'N':
                s = LONG[q['scene']]; d = D[s]; w = q['tasks_with_noun'] or [t for t in range(31) if T[t][0] == s]
                for st in range(5): t = -1 if rng.random() > .6 else d if d in w and rng.random() < pull else int(rng.choice(w)); row('N:%d:%d' % (q['id'], st), q['id'], q['text'], first[s], st, t)
    else:
        for q in S.values():
            if q['part'] == part:
                s = LONG[q['scene']]; t = q['task']; d = D[s]; k = {'object': 'place', 'place': 'object'}.get(q['kind']); match = part != 'A' or s == 'K2' or d is not None and k is not None and cls(t, k, d) == 'in'; w = q.get('predicted')
                for st in range(3 if part == 'C' else 5): u = rng.random(); x = t if u < ok else dest(s, t, match) if u < ok+other else -1; x = w if part == 'B' and q['kind'] == 'owned' and rng.random() < pull/2 else x; row('%s:%d:%d' % (part, q['id'], st), q['id'], q['text'], t, st, x)
    return L
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'selftest':
        name = sys.argv[2]; pull, noun = dict(none=(0, False), pattern=(.6, True), everywhere=(.6, False), weak=(.3, True))[name]; rng = np.random.default_rng(1); c = collections.Counter(); n = int(sys.argv[3])
        for _ in range(n):
            D = {s: int(rng.choice([t for t in range(31) if T[t][0] == s and t not in (15, 20)])) for s in K}; got = {s: v['default'] for s, v in defaults(fake('E', rng, D, .7, False)).items()}; c['default found'] += sum(got[s] == D[s] for s in K)/6
            for q, f in (('nouns', nouns), ('kept', kept)): r = f(fake('N' if q == 'nouns' else 'A', rng, D, pull, noun), D); [c.update({q+' '+t: r[t].get('verdict') == '通过'}) for t in ('test1', 'test2')]
            c['general'] += general(fake('C', rng, D, pull, False), D)['test'].get('verdict') == '通过'; r = phrase(fake('B', rng, D, pull, False)); c['phrase'] += r['on top of']['verdict'] == '有效果'; c['close the'] += r['close the']['verdict'] == '有效果'
        print(name, {k: round(v/n, 2) for k, v in c.items()}); sys.exit()
    if what == 'general': assert (O/'check_rules_fixed.txt').exists(), '动手前检查的规则还没有固定，不能看 C 部分'
    out = O/(what+'.json'); assert not out.exists(), '已经分析过：%s' % out
    if what == 'defaults': r = defaults(load('E'))
    else:
        D = {s: v['default'] for s, v in read(O/'defaults.json').items()}; r = dict(nouns=lambda: nouns(load('N'), D), kept=lambda: kept(load('A'), D), phrase=lambda: phrase(load('B')), general=lambda: general(load('C'), D))[what]()
    out.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8'); print(json.dumps(r, indent=1, ensure_ascii=False))
    ps = {q: read(O/(q+'.json')) for q in ('general', 'kept', 'nouns') if (O/(q+'.json')).exists()}
    if what in ('general', 'kept', 'nouns'): ps = {q: 1. if v['p'] is None else v['p'] for q, v in ps.items()}; print('三个问题一起校正（Holm）：', holm(ps) if len(ps) == 3 else '还没有全部完成；目前的 p：%s，最后至多乘以 3' % ps)
