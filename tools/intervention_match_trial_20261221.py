"""Second part of the design trial (reads pool_trial.json, no model): sets matched on own similarity."""
import json, random
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1]/'reports/intervention_design_20261221'; P = json.load(open(D/'pool_trial.json'))['pool']; rng = random.Random(1); out = []
for t in range(10):
    q = [p for p in P if p['task'] == t]; own = np.array([p['own'] for p in q]); comp = np.array([p['comp'] for p in q]); H = np.where(own <= np.quantile(own, .5))[0]
    res = comp[H]-np.polyval(np.polyfit(own[H], comp[H], 1), own[H]); o = H[np.argsort(res)]; k = max(8, len(o)//5); lo, hi = o[:k], o[-k:]; best = None
    for _ in range(4000):
        a, b = rng.sample(list(lo), 5), rng.sample(list(hi), 5); d = abs(own[a].mean()-own[b].mean())
        if d <= .02 and (best is None or comp[b].mean()-comp[a].mean() > best[0]): best = (comp[b].mean()-comp[a].mean(), a, b)
    if best is None: print(t, 'no matched pair'); continue
    a, b = best[1:]; r = rng.sample(range(len(q)), 5); out.append([own[a].mean(), comp[a].mean(), own[b].mean(), comp[b].mean()])
    print('%d far own %.2f comp %.2f | near own %.2f comp %.2f' % (t, *out[-1]), '|', q[a[0]]['text'], '|', q[b[0]]['text'])
print('mean', np.round(np.mean(out, 0), 3))
