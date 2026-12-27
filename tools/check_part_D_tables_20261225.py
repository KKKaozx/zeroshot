"""Independent recount for docs/PHRASE_TEST_NOTE_20261225_zh.md: part D classes by hand-written rule, distances, pairs within 0.25, nearest-task changes."""
import json, re, collections; from pathlib import Path; import numpy as np
O = Path(__file__).resolve().parents[1]/'reports/phrase_test_20261225'; S = json.loads((O/'sentences_v2.json').read_text(encoding='utf-8')); z = np.load(O/'vla_text.npz'); c, d = z['cos'], z['distance']; P = json.loads((O/'part_D_predictions.json').read_text(encoding='utf-8'))
for p in P: a, b = ('bowl' in re.findall('[a-z]+', p[k].lower()) for k in ('new_place', 'new_object')); assert p['bowl_word_explanation'] == {(True, False): 'place', (False, True): 'object', (False, False): 'equal'}[a, b] == {3: 'place', 4: 'place', 6: 'object'}.get(p['task'], 'equal') and S[p['new_place_id']]['text'] == p['new_place'] and S[p['new_object_id']]['text'] == p['new_object']
g = np.array([d[p['new_place_id']]-d[p['new_object_id']] for p in P]); print('place version closer', (g < 0).sum(), 'of', len(g), 'mean', g.mean().round(3), 'within .25:', (abs(g) <= .25).sum(), collections.Counter(p['task'] for p, x in zip(P, g) if abs(x) <= .25)); assert np.allclose(d, [1-c[q['id'], q['task']] for q in S])
for part in ('A place phrase', 'C action phrase', 'C2 clause first'):
    for ph in sorted({q['phrase'] for q in S if q['part'] == part}):
        k = {v: {(q['task'], q['carrier']): (int(c[q['id']].argmax()), q) for q in S if q['part'] == part and q['phrase'] == ph and q['version'] == v} for v in ('owned', 'control')}
        print(part[:3], ph[:10], {v: (sum(n == q['task'] for n, q in x.values()), sum(n in q['predicted'] for n, q in x.values()), len(x)) for v, x in k.items()}, 'differ', sum(k['owned'][i][0] != k['control'][i][0] for i in k['owned']))
