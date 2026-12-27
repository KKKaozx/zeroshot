"""Development look 2 (saved data, not a test): choose a threshold on some sentences so that 'executed and performs another task' stays <= alpha (conformal risk control, unit = sentence), then check it on others."""
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; z = np.load(R/'reports/preexec_look_20261225.npz'); Y, T = z['Y'], z['task']; W = Y == 1; n = len(T); rng = np.random.default_rng(0)
def thr(x, w, a):
    v = np.sort(x.ravel()); m = len(x); o = np.argsort(x.ravel()); j = np.cumsum(w.ravel()[o])/x.shape[1]; ok = np.r_[True, (j+1)/(m+1) <= a]; ends = np.r_[True, v[1:] != v[:-1], True]; ok &= ends; k = np.nonzero(ok)[0].max(); return -np.inf if k == 0 else v[k-1]
def ev(x, w, y, t): e = x <= t; return e.mean(), (e & w).mean(), (e & w).sum()/max(e.sum(), 1), ((~e) & (y == 0)).mean()
for a in (.05, .10):
    print('\ntarget: at most %.0f%% of all requests executed as another task' % (100*a)); print('%-52s %s' % ('signal', 'same tasks, other sentences: executed / wrong / wrong among executed / asked although it would succeed || a task not used for the threshold: executed / wrong, tasks above the target'))
    for k in z.files:
        if k in ('Y', 'task') or 'yes_no' in k: continue
        x = z[k].astype(float); r = []
        for _ in range(40): p = rng.permutation(n); c, t = p[:n//2], p[n//2:]; r.append(ev(x[t], W[t], Y[t], thr(x[c], W[c], a)))
        l = np.array([ev(x[T == g], W[T == g], Y[T == g], thr(x[T != g], W[T != g], a)) for g in range(10)]); m = np.mean(r, 0)
        print('%-52s %3.0f%% / %.1f%% / %.1f%% / %.0f%% || %3.0f%% / %.1f%%, %d of 10 (worst %.0f%%)' % (k[:52], *(100*m), 100*l[:, 0].mean(), 100*l[:, 1].mean(), (l[:, 1] > a).sum(), 100*l[:, 1].max()))
u = Y.astype(int); print('\nsentences whose five states do not all end the same way: %.0f%%; sentences with at least one other-task episode: %d; with 3 or more: %d' % (100*(u != u[:, :1]).any(1).mean(), (W.sum(1) > 0).sum(), (W.sum(1) >= 3).sum()))
