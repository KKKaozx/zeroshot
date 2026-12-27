"""Independent recheck of the own-policy phrase test: raw files only, nothing imported from the frozen analysis; scipy for the test. Plus description by task and sentence."""
import json, collections, re, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[1]; F = R/'reports/phrase_test_own_20261227'; S = {q['id']: q for q in json.loads((R/'reports/phrase_test_20261225/sentences_v2.json').read_text(encoding='utf-8'))}
D = {}
for c in ('none', 'paraphrase'):
    for s in range(42, 52):
        L = []
        for t in range(10):
            for e in json.loads((F/('libero_goal_%s_s%d/task_%d.json' % (c, s, t))).read_text(encoding='utf-8'))['episodes']:
                later = sorted((v, int(k)) for k, v in e['first_tick'].items() if v > 0 and int(k) != t); L.append((e['sentence'], t, bool(e['success']), t if e['success'] else later[0][1] if later else None))
        D[c, s] = L
print('episodes', sum(map(len, D.values())), {len(v) for v in D.values()}); q0 = S[min(S)]; print(q0)
A = [q for q in S.values() if q['phrase'] == 'on top of' and q['part'] == 'A place phrase']; print('part A', collections.Counter((q['task'], q['version']) for q in A)); print([(q['task'], q['version'], q['text'], q['predicted']) for q in A][:9])
aim = lambda q: q['predicted'] if isinstance(q['predicted'], list) else [q['predicted']]
for c in ('none', 'paraphrase'):
    r = {}
    for s in range(42, 52):
        g = collections.defaultdict(list)
        for i, t, ok, did in D[c, s]:
            q = S[i]
            if q['phrase'] == 'on top of' and q['part'] == 'A place phrase': g[q['version'], t].append((did in aim(q), ok, did))
        r[s] = g
    d = np.array([np.mean([np.mean([x[0] for x in r[s]['owned', t]])-np.mean([x[0] for x in r[s]['control', t]]) for t in sorted({k[1] for k in r[s]})]) for s in r]); pooled = np.array([np.mean([x[0] for k, v in r[s].items() if k[0] == 'owned' for x in v])-np.mean([x[0] for k, v in r[s].items() if k[0] == 'control' for x in v]) for s in r])
    print('\n', c, 'difference %.1f (pooled within seed %.1f) p %.5f' % (100*d.mean(), 100*pooled.mean(), wilcoxon(pooled, method='exact').pvalue), 'per seed', (100*pooled).round(0).tolist())
    for v in sorted({k[0] for k in r[42]}):
        for t in sorted({k[1] for k in r[42]}):
            x = [y for s in r for y in r[s][v, t]]
            if x: print('   %-9s task %d: %4d episodes, cabinet task %.1f%%, own task %.1f%%, performed %s' % (v, t, len(x), 100*np.mean([y[0] for y in x]), 100*np.mean([y[1] for y in x]), dict(collections.Counter(str(y[2]) for y in x).most_common(5))))
    w = collections.defaultdict(list); [w[S[i]['text']].append(did in aim(S[i])) for s in r for i, t, ok, did in D[c, s] if S[i]['phrase'] == 'on top of' and S[i]['part'] == 'A place phrase' and S[i]['version'] == 'owned']; print('   sentences:', sorted(((round(100*np.mean(v)), k) for k, v in w.items()), reverse=True))
