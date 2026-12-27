"""Nearest-task table of the phrase-test sentences in VLA-Adapter's own language representation (instruction only, no image; mean over the instruction tokens, last layer, centred on the ten originals: the same definition as place B of the LIBERO-Para analysis). Text only, no policy result is read."""
import json, collections, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R/'reports/phrase_test_20261225'; S = json.loads((O/'sentences_v2.json').read_text(encoding='utf-8')); L0 = R/'reports/formal_vla_para_20261220/repr/language'; L = O/'vla_language/repr/language'
refs = np.stack([np.load(L0/('task%d.npz' % t))['original_eval%d' % t].astype(np.float32).mean(1) for t in range(10)]); z = {t: np.load(L/('task%d.npz' % t)) for t in range(10)}
X = np.stack([z[q['task']]['s%03d' % q['id']].astype(np.float32).mean(1) for q in S]); m = refs.mean(0); r = refs-m; r /= np.linalg.norm(r, axis=-1, keepdims=True); x = X-m; x /= np.linalg.norm(x, axis=-1, keepdims=True); C = np.einsum('nld,tld->nlt', x, r)
# check: two sentences of this list also occur in LIBERO-Para; the saved similarities of 22 December must be reproduced
P = np.load(R/'reports/para_prediction_20261222/sims.npz'); n = lambda s: ' '.join(s.lower().replace(',', '').split()); old = {(int(t), n(str(s))): b for t, s, b in zip(P['task'], P['text'], P['B'])}; hit = [(q['id'], abs(old[q['task'], n(q['text'])]-C[q['id']]).max()) for q in S if (q['task'], n(q['text'])) in old]; assert hit and max(h[1] for h in hit) < 2e-3, hit; print('shared sentences, largest difference from the saved values', hit)
clip = np.load(O/'clip_text.npz')['cos']; full = {}
def table(C, name, ids):
    print('\n'+name); out = {}
    g = collections.defaultdict(list)
    for q in S:
        if q['id'] in ids and q['part'] != 'plain' and q['part'][0] != 'B': g[q['part'], q['phrase'], q['version']].append(q)
    for k, v in g.items():
        near = [int(C[q['id']].argmax()) for q in v]; own = np.mean([a == q['task'] for a, q in zip(near, v)]); pr = np.mean([a in q['predicted'] for a, q in zip(near, v)]); sh = np.mean([max(C[q['id']][q['predicted']])-C[q['id']][q['task']] for q in v]) if v[0]['predicted'] else float('nan')
        out['|'.join(k)] = dict(n=len(v), own=own, predicted=pr, default=float(np.mean([a == 5 for a in near])), predicted_minus_own=float(sh)); print('  %-16s %-29s %-9s n %3d  nearest own %3.0f%%  predicted %3.0f%%  cabinet(5) %3.0f%%  similarity predicted-own %+.2f' % (*k, len(v), 100*own, 100*pr, 100*out['|'.join(k)]['default'], sh))
    return out
full['last layer'] = table(C[:, -1], 'VLA-Adapter language, last layer', set(range(705))); full['layer 12'] = table(C[:, 12], 'VLA-Adapter language, layer 12 (sensitivity)', set(range(705)))
for a in ('C action phrase', 'C2 clause first'):      # change caused by the phrase itself: owned minus control, same task and carrier
    for ph in sorted({q['phrase'] for q in S if q['part'] == a}):
        v = {(q['task'], q['carrier'], q['version']): q for q in S if q['part'] == a and q['phrase'] == ph}; d = [max(C[v[t, c, 'owned']['id'], -1][v[t, c, 'owned']['predicted']])-max(C[v[t, c, 'control']['id'], -1][v[t, c, 'owned']['predicted']]) for t, c, w in v if w == 'owned']; e = [int(C[v[t, c, 'owned']['id'], -1].argmax()) != int(C[v[t, c, 'control']['id'], -1].argmax()) for t, c, w in v if w == 'owned']
        print('  %-16s %-29s similarity to the predicted task, phrase minus control %+.3f; nearest task differs within the pair %d/%d' % (a, ph, np.mean(d), sum(e), len(e)))
dist = 1-C[np.arange(705), -1, [q['task'] for q in S]]; pairs = json.loads((O/'part_D_predictions.json').read_text(encoding='utf-8')); print('\npart D: distance to the own original (1 - similarity), new place / new object / closest pairs')
for t in (2, 3, 4, 6, 7, 8): a = np.array([[dist[p['new_place_id']], dist[p['new_object_id']]] for p in pairs if p['task'] == t]); print('  task', t, a.mean(0).round(2), 'pair differences', (a[:, 0]-a[:, 1]).round(2))
np.savez(O/'vla_text.npz', cos=C[:, -1].astype(np.float32), distance=dist.astype(np.float32)); (O/'vla_text_table.json').write_text(json.dumps(full, indent=1))
