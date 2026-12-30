"""Second calculation of the MiniVLA results for N, A, B; does not import the locked analysis program (only its hand-made task table T is copied by reading)."""
import collections, itertools, json, glob, os, re, sys
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, 'tools'); from minivla_analysis_20261227 import T
rd = lambda p: json.load(open(p, encoding='utf-8')); ep = lambda p: [json.loads(l) for l in open('reports/formal_minivla_20261227/%s.jsonl' % p, encoding='utf-8')]
S = {q['id']: q for q in rd('reports/minivla_sentences_20261226/sentences_v3.json')}; X = {q['id']: q for q in rd('reports/minivla_requests_20261226/requests.json')}; DEF = {'K4': 7, 'K5': 12, 'K9': 20, 'L2': 23}; mean = lambda v: sum(v, Fr(0))/len(v)
def done(e, asked=None):
    g = {int(k): v for k, v in e['goal_first_tick'].items() if v and v > 0}
    if asked in g: return asked
    return min(g, key=lambda k: (g[k], k)) if g else None
def flip(d): t = abs(sum(d)); return sum(abs(sum(s*x for s, x in zip(q, d))) >= t for q in itertools.product((1, -1), repeat=len(d)))/2**len(d)
A = [(S[e['id']], e['env'], done(e, e['env'])) for e in ep('A')]
# question 2
def match(t, kept, D): a, b = T[t], T[D]; return a[1] == b[1] if kept == 'object' else (True if a[2] == b[2] else None if a[3] == b[3] else False)
def rate(t, D, want): v = [Fr(int(w == D)) for q, x, w in A if x == t and q['kind'] in ('object', 'place') and match(t, 'place' if q['kind'] == 'object' else 'object', D) is want]; return mean(v) if v else None
diff = {}
for sc, D in DEF.items():
    for t in sorted({x for _, x, _ in A if T[x][0] == sc and x != D}):
        a, b = rate(t, D, True), rate(t, D, False)
        if a is not None and b is not None: diff[t] = a-b
print('Q2 test 1', {t: float(v) for t, v in diff.items()}, float(mean(list(diff.values()))), 'p', flip(list(diff.values())))
def r2(sc, D): v = [Fr(int(w == D)) for q, x, w in A if T[x][0] == sc and x != D and q['kind'] in ('object', 'place') and match(x, 'place' if q['kind'] == 'object' else 'object', D)]; return mean(v) if v else None
def placebo(f, scenes):
    tab = {s: {t: f(s, t) for t in T if T[t][0] == s and (t < 31 and t != 15 or t == DEF[s])} for s in scenes}; tab = {s: {t: v for t, v in d.items() if v is not None} for s, d in tab.items()}; tab = {s: d for s, d in tab.items() if DEF[s] in d}; real = sum(d[DEF[s]] for s, d in tab.items()); c = list(itertools.product(*[d.values() for d in tab.values()])); return sorted(tab), float(real/len(tab)), sum(sum(x) >= real for x in c)/len(c), len(c), {s: {t: round(float(v), 3) for t, v in d.items()} for s, d in tab.items()}
print('Q2 test 2', placebo(r2, DEF))
# default task among all episodes and among failures, one and both nouns replaced
for name, ks in (('one noun', ('object', 'place')), ('both nouns', ('both',)), ('object only', ('object',)), ('place only', ('place',))):
    v = [(x, w) for q, x, w in A if q['kind'] in ks and T[x][0] in DEF and x != DEF[T[x][0]]]; f = [(x, w) for x, w in v if w != x]; o = [(x, w) for x, w in f if w is not None]; h = lambda L: sum(w == DEF[T[x][0]] for x, w in L); print('%-11s episodes %d success %.3f | default: of all %.3f, of failures %.3f (%d/%d), of wrong tasks %.3f (%d/%d)' % (name, len(v), 1-len(f)/len(v), h(v)/len(v), h(f)/len(f), h(f), len(f), h(o)/len(o), h(o), len(o)))
# question 3
N = [(X[e['id']], done(e)) for e in ep('N')]; sc_of = {'KITCHEN_SCENE4': 'K4', 'KITCHEN_SCENE5': 'K5', 'KITCHEN_SCENE9': 'K9', 'LIVING_ROOM_SCENE2': 'L2'}; has = {}
for q, _ in N: has.setdefault((sc_of.get(q['scene']), q['noun']), set(q['tasks_with_noun']))
per = []
for c in range(12):
    v = []
    for s, D in DEF.items(): f = lambda y: mean([mean([Fr(int(w == D)) for q, w in N if sc_of.get(q['scene']) == s and q['noun'] == n and q['carrier'] == c]) for (z, n), g in has.items() if z == s and n != 'blicket' and (D in g) == y]); v.append(f(True)-f(False))
    per.append(mean(v))
print('Q3 test 1 %.4f p' % float(mean(per)), flip(per))
def r3(s, t):
    ns = [n for (z, n), g in has.items() if z == s and t in g and len(g) > 1]; v = []
    for n in ns: w = [w for q, w in N if sc_of.get(q['scene']) == s and q['noun'] == n and w is not None]; v.append(Fr(sum(x == t for x in w), max(1, len(w))))
    return mean(v) if v else None
print('Q3 test 2', placebo(r3, ['K4', 'K5', 'L2', 'K9']))
b = [(done(e)) == DEF.get(sc_of.get(q['scene'])) for e in ep('N') for q in [X[e['id']]] if q['noun'] == 'blicket' and sc_of.get(q['scene'])]; print('invented word -> default', sum(b), len(b))
# phrases
B = [(S[e['id']], done(e, e['env'])) for e in ep('B')]
for ph in ('on top of', 'close the'):
    g = collections.defaultdict(list); [g[q['task'], q['opening'], q['kind']].append(Fr(int(w == q['predicted']))) for q, w in B if q['phrase'] == ph]; d = {k[:2]: mean(v)-mean(g[k[0], k[1], 'control']) for k, v in g.items() if k[2] == 'owned'}; nz = [x for x in d.values() if x]; print(ph, 'pairs', len(d), 'diff %.4f' % float(mean(list(d.values()))), 'pairs that are not zero', len(nz), 'p', flip(nz) if nz else 1, 'by task', {t: float(mean([v for k, v in d.items() if k[0] == t])) for t in sorted({k[0] for k in d})})
F = [os.path.basename(f)[:-5] for f in glob.glob('training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90/*.bddl')]; o = [f for f in F if '_on_top_of_' in f]; print('LIBERO-90 instructions with "on top of":', len(o), collections.Counter(f.split('_on_top_of_')[1] for f in o)); print([f for f in F if 'black_bowl' in f and 'plate' in f and 'SCENE5' in f], [f for f in o if 'black_bowl' in f])
print('nearest scenes: "on top of the plate" in training:', any('on_top_of_the_plate' in f for f in F))
