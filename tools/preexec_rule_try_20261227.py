"""Development look 4 (VLA-Adapter, saved data only; the reworded sentences do not exist yet): try the selection rule and the area on the three signals that exist. No MiniVLA outcome is read."""
import itertools, numpy as np
from pathlib import Path
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; S = np.load(R/'reports/para_prediction_20261222/sims.npz'); Z = np.load(R/'reports/preexec_look_20261225.npz'); C = np.load(R/'reports/default_explanation_20261223/para_chunks.npz')
ix = {k: i for i, k in enumerate(S['key'])}; I = np.array([ix[k] for k in C['key']]); T, Y = Z['task'], Z['Y']; W = Y == 1; A, E = S['A'][I], S['E'][I]; print('chunk range per dimension', C['E'].min((0, 1, 2)).round(2), C['E'].max((0, 1, 2)).round(2))
near = np.repeat((A[:, 0]+1e-6*A[:, 2]).argmax(1)[:, None], 5, 1); top = E.max(-1); X = dict(S2=np.repeat(1-A[:, 1].max(1)[:, None], 5, 1), S3=-top, S4=top-np.take_along_axis(E, near[..., None], -1)[..., 0])
P = {k: (rankdata(x)/x.size).reshape(x.shape) for k, x in X.items()}
def area(x, w):      # average share of another task among the executed, over all shares executed; equal scores are averaged
    x, w = x.ravel(), w.ravel().astype(float); u, inv = np.unique(x, return_inverse=True); m = np.bincount(inv, w)/np.bincount(inv); o = np.argsort(x); v = m[inv][o]; return (np.cumsum(v)/np.arange(1, len(v)+1)).mean()
sets = [c for n in (1, 2, 3) for c in itertools.combinations(P, n)]; D = np.array([[area(sum(P[k] for k in c)[T == t], W[T == t]) for t in range(10)] for c in sets])
print('no information (share of another task)', round(float(np.mean([W[T == t].mean() for t in range(10)])), 3)); [print('+'.join(c), 'mean area %.3f' % d.mean(), d.round(3)) for c, d in zip(sets, D)]
J = [i for i, c in enumerate(sets) if len(c) > 1]; print('left-out choice', ['+'.join(sets[min(J, key=lambda i: np.delete(D[i], t).mean())]) for t in range(10)])
