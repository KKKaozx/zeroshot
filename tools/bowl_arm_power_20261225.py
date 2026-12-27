"""Design of the new arm: how often are bowl frames drawn, and how likely is the test to find a drop? Uses the existing per-seed values (known results)."""
import json, itertools, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; z = np.load(R/'reports/bowl_demos_20261225/demos.npz'); E = json.loads((R/'reports/bowl_demos_20261225/existing_share.json').read_text()); L = np.array([z['length'][z['task'] == t].sum() for t in range(10)], float); B = [1, 3, 4, 5]
for f in (1, 1/2, 1/4, 1/6): w = L.copy(); w[B] *= f; w /= w.sum(); print('bowl demonstrations drawn %.2f as often: bowl tasks %.1f%% of the samples (tasks 3,4,5: %.1f%%), largest other task %.1f%%' % (f, 100*w[B].sum(), 100*w[[3, 4, 5]].sum(), 100*np.delete(w, B).max()))
SG = {n: np.array(list(itertools.product([-1, 1], repeat=n))) for n in range(1, 11)}
def p(d):
    d = d[np.abs(d) > 1e-12]; n = len(d)
    if n == 0: return 1.
    a = np.abs(d); r = np.array([(a < x).sum()+((a == x).sum()+1)/2 for x in a]); return (np.abs(SG[n]@r) >= abs(np.sign(d)@r)-1e-9).mean()
rng = np.random.default_rng(0); a, b = np.array(E['none']), np.array(E['paraphrase'])
Y = {'share of the completions': (a[:, 2], b[:, 2]), 'bowl moved first, of all 500 episodes': (a[:, 4]*a[:, 5]/a[:, 0], b[:, 4]*b[:, 5]/b[:, 0])}
for k, (x, y) in Y.items():
    d = y-x; print('\n%s: mean %.2f, sd over seeds %.2f; same seed in the two existing kinds of training: correlation %.2f, sd of the difference %.2f, noise per difference values %s' % (k, x.mean(), x.std(ddof=1), np.corrcoef(x, y)[0, 1], d.std(ddof=1), d.round(2)))
    for pair in ('paired as well as the existing kinds', 'not paired at all'):
        for n in (5, 10):
            o = []
            for r in (0, .3, .5, .7, .9):
                c = []
                for _ in range(1500):
                    i = rng.permutation(10)[:n] if n < 10 else np.arange(10); base = x[i]; other = np.clip((base+rng.choice(d-d.mean(), n) if pair[0] == 'p' else rng.choice(x, n)), 0, 1)*(1-r); q = other-base; c.append(p(q) < .05 and q.mean() <= -.1)
                o.append('%.0f%%: %.2f' % (100*r, np.mean(c)))
            print('  %-38s %2d seeds, chance to find a relative drop of' % (pair, n), o)
