"""How close are the beginnings of the three bowl tasks (3, 4, 5) really? Hand position at step k, and whole path up to step k, between task means (cm)."""
import numpy as np, itertools
from pathlib import Path
z = np.load(Path(__file__).resolve().parents[1]/'reports/bowl_demos_20261225/demos.npz'); T = z['task']; P = np.stack([z['path'][T == t].mean(0) for t in range(10)])*100
C = list(itertools.combinations((3, 4, 5), 2)); O = [(i, j) for i, j in itertools.combinations(range(10), 2) if not (i in (3, 4, 5) and j in (3, 4, 5))]
for name, f in (('position', lambda k: np.linalg.norm(P[:, None, k]-P[None, :, k], axis=-1)), ('path', lambda k: np.sqrt(((P[:, None, 1:k+1]-P[None, :, 1:k+1])**2).sum(-1).mean(-1)))):
    for k in (8, 16, 24, 32, 40, 48, 56, 64):
        D = f(k); o = sorted((round(float(D[p]), 1), p) for p in O); M = np.array([D[list(c)][:, list(c)].sum()/6 for c in itertools.combinations(range(10), 3)]); own = D[[3, 4, 5]][:, [3, 4, 5]].sum()/6
        print('%-8s step %2d  plate-stove %.1f, plate-cabinet %.1f, stove-cabinet %.1f | closest other pairs %s | median of other pairs %.1f | rank of this trio among 120: %d' % (name, k, *[D[c] for c in C], o[:3], np.median([x for x, _ in o]), 1+(M < own-1e-9).sum()))
