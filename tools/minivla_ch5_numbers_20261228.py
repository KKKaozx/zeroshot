"""Numbers and pictures for thesis section 5.6 (parts A and B). Descriptive only."""
import collections, json, sys
import numpy as np
from PIL import Image
sys.path[:0] = ['tools']; import minivla_analysis_20261227 as m, minivla_section7_20261227 as s
D = s.defaults(); S = [q for q in s.sentences() if q['part'] == 'A']; task = np.array([q['task'] for q in S]); E = m.load('A'); near = {n: dict(zip([q['id'] for q in S], s.margins(M, task)[1].tolist())) for n, M in (('language', s.language_table(S)), ('TF-IDF', s.text_table(S)))}
V = [(e, m.where(e)) for e in E]; W = [(e, w) for e, w in V if w not in (-1, e['env'])]; k = lambda e: m.T[e['env']][0]
print('part A: episodes', len(V), 'success', sum(w == e['env'] for e, w in V), 'another task', len(W), 'nothing', sum(w < 0 for _, w in V))
F = [(e, w) for e, w in W if D[k(e)] is not None and e['env'] != D[k(e)]]; print('guess, four scenes', len(F), 'default', sum(w == D[k(e)] for e, w in F), {n: sum(w == x[e['id']] for e, w in F) for n, x in near.items()})
for sc in ('K2', 'L3'): print(sc, collections.Counter(w for e, w in W if k(e) == sc).most_common(), 'nearest', {n: sum(w == x[e['id']] for e, w in W if k(e) == sc) for n, x in near.items()})
print('by scene', {sc: (sum(w == D[sc] for e, w in F if k(e) == sc), sum(k(e) == sc for e, _ in F)) for sc in ('K4', 'K5', 'K9', 'L2')})
B = m.load('B'); G = collections.defaultdict(list)
for e in B:
    q = m.S[e['id']]
    if q['phrase'] == 'on top of': G[q['task'], q['kind']].append((e, m.where(e)))
for g, L in sorted(G.items()): print(g, len(L), 'success', sum(w == e['env'] for e, w in L), 'phrase task', sum(w == m.S[e['id']]['predicted'] for e, w in L), 'openings', len({m.S[e['id']]['opening'] for e, _ in L}), 'step at which it was completed', sorted(e['goal_first_tick'][str(w)] for e, w in L if w >= 0)[::15])
print('also completed the asked task', sum(str(e['env']) in e['goal_first_tick'] for e, w in G[13, 'owned']))
L = [e for e, w in G[13, 'owned'] if w == 14]; rows = []
for e in (L[0], L[37], L[-1]):
    z = np.load('reports/formal_minivla_20261227/images/B/'+e['key'].replace(':', '_')+'.npz'); t = z['moments'].tolist(); rows.append(np.concatenate([z['agent'][t.index(q)][::-1] for q in (0, 40, 80, 120, 180, 320)], 1)); print(e['key'], e['text'], 'cabinet at step', e['goal_first_tick']['14'])
Image.fromarray(np.concatenate(rows)).save('reports/minivla_film_20261228/check.png')
