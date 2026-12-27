"""Statistics for the prediction test. `python tools/para_stats_20261222.py` runs the self-test on synthetic data."""
import numpy as np
from scipy.stats import rankdata, binomtest
N = 10000
def auc(score, y):
    """probability that a positive (y=1) has a higher score than a negative; ties 0.5"""
    y = np.asarray(y, bool); n, m = y.sum(), (~y).sum(); r = rankdata(score); return float((r[y].sum()-n*(n+1)/2)/(n*m)) if n and m else float('nan')
def within(score, y, task, use): return float(np.mean([auc(score[task == t], y[task == t]) for t in use]))
def perm_auc(score, y, task, use, seed=0, n=N):
    rng = np.random.default_rng(seed); obs = within(score, y, task, use); tot = np.zeros(n)
    for t in use:
        k = task == t; r = rankdata(score[k]); a = int(y[k].sum()); m = k.sum()
        idx = np.argpartition(rng.random((n, m)), a-1, axis=1)[:, :a]; tot += (r[idx].sum(1)-a*(a+1)/2)/(a*(m-a))
    return obs, (1+int((np.abs(tot/len(use)-.5) >= abs(obs-.5)-1e-12).sum()))/(1+n)
def perm_diff(s1, s2, y, task, use, seed=0, n=N):
    """within-task ranks of the two scores are swapped at random for each paraphrase; returns AUC1-AUC2 and two-sided p"""
    rng = np.random.default_rng(seed); obs = within(s1, y, task, use)-within(s2, y, task, use); tot = np.zeros(n)
    for t in use:
        k = task == t; a, b = rankdata(s1[k]), rankdata(s2[k]); yy = y[k].astype(bool); p = yy.sum(); m = (~yy).sum()
        for lo in range(0, n, 1000):
            sw = rng.random((min(1000, n-lo), k.sum())) < .5; r1 = rankdata(np.where(sw, b, a), axis=1); r2 = rankdata(np.where(sw, a, b), axis=1)
            tot[lo:lo+len(sw)] += (r1[:, yy].sum(1)-r2[:, yy].sum(1))/(p*m)
    return obs, (1+int((np.abs(tot/len(use)) >= abs(obs)-1e-12).sum()))/(1+n)
def boot(values, seed=0, n=N):
    """values: one number per task (or [task, k]); resamples whole tasks"""
    v = np.asarray(values, float); i = np.random.default_rng(seed).integers(0, len(v), (n, len(v))); return np.percentile(v[i].mean(1), [2.5, 97.5], axis=0).tolist()
def boot_pool(num, den, seed=0, n=N):
    num, den = np.asarray(num, float), np.asarray(den, float); i = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    return np.percentile(num[i].sum(1)/den[i].sum(1), [2.5, 97.5]).tolist()
def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); x, y = int((a & ~b).sum()), int((~a & b).sum()); return x, y, float(binomtest(x, x+y, .5).pvalue) if x+y else 1.
def logistic(X, y, l2=1., it=50):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1]); P = np.eye(X.shape[1])*l2; P[0, 0] = 0
    for _ in range(it):
        p = 1/(1+np.exp(-X@w)); g = X.T@(p-y)+P@w; H = (X*(p*(1-p))[:, None]).T@X+P; d = np.linalg.solve(H, g); w -= d
        if np.abs(d).max() < 1e-9: break
    return w
def lofo(F, y, task, use):
    """fitted on all other tasks, tested on the one left out: AUC within it and log loss"""
    A, L = [], []
    for t in use:
        tr = (task != t) & np.isin(task, use); te = task == t; mu, sd = F[tr].mean(0), F[tr].std(0); w = logistic((F[tr]-mu)/sd, y[tr].astype(float))
        q = 1/(1+np.exp(-(w[0]+((F[te]-mu)/sd)@w[1:]))); A.append(auc(q, y[te])); L.append(float(-np.mean(np.where(y[te], np.log(q), np.log(1-q)))))
    return A, L
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    s = rng.integers(0, 9, 60).astype(float); y = rng.random(60) < .4
    assert abs(auc(s, y)-np.mean([(a > b)+.5*(a == b) for a in s[y] for b in s[~y]])) < 1e-12; assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    use = list(range(8)); task = np.repeat(use, 100); n = 1000; pa, pd_, po = [], [], []
    for r in range(200):
        y = rng.random(800) < .3; z = rng.normal(size=800); a, b = z+rng.normal(size=800), z+rng.normal(size=800)
        pa.append(perm_auc(a, y, task, use, r, n)[1]); pd_.append(perm_diff(a+y, b+y, y, task, use, r, 200)[1] if r < 100 else np.nan)
    print('false positive rate at 0.05: one AUC %.3f, difference of two equally good scores %.3f (should be near 0.05)' % (np.mean(np.array(pa) < .05), np.nanmean(np.where(np.isnan(pd_), np.nan, np.array(pd_) < .05))))
    y = rng.random(800) < .3; good = y*2+rng.normal(size=800); bad = y*.5+rng.normal(size=800); o, p = perm_diff(good, bad, y, task, use); print('real difference %.3f p %.4f' % (o, p)); assert o > .15 and p < .001
    assert mcnemar([1]*10+[0]*2, [0]*10+[1]*2)[:2] == (10, 2) and abs(mcnemar([1]*10+[0]*2, [0]*10+[1]*2)[2]-2*sum(__import__('math').comb(12, i) for i in range(3))/2**12) < 1e-12
    A, L = lofo(np.c_[good, rng.normal(size=800)], y, task, use); assert np.mean(A) > .88; X = rng.normal(size=(4000, 1)); w = logistic(X, (rng.random(4000) < 1/(1+np.exp(-(.5+1.5*X[:, 0])))).astype(float)); print('logistic recovers (0.5, 1.5):', w.round(2)); assert abs(w-[.5, 1.5]).max() < .2
    print('SELF_TEST_OK')
