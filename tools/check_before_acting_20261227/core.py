"""Check before acting: all calculations (docs/CHECK_RULES_20261227_zh.md). Pure numpy; reads nothing, so it can be tested with made-up data.
Every signal: larger = more dangerous. Outcome codes: 0 the asked task, 1 another task, 2 nothing, 3 asked the user."""
import collections, itertools, math, re
import numpy as np
from scipy.stats import rankdata, wilcoxon

SIGNALS = ('S1', 'S2', 'S3', 'S4'); COMBOS = [c for n in (2, 3, 4) for c in itertools.combinations(SIGNALS, n)]; RIGHT, WRONG, NOTHING, ASKED = 0, 1, 2, 3
# ---------- text
words = lambda s: re.findall(r'\w+', s.lower())
def tfidf(refs, unknown):       # the same as tools/para_predictors_20261222.py for the ten instructions; any number of instructions here
    df = collections.Counter(w for o in refs for w in set(words(o))); idf = lambda w: math.log((len(refs)+1)/(1+df.get(w, 0)))+1
    return lambda s: {w: c*idf(w) for w, c in collections.Counter(words(s)).items() if unknown or w in df}
def trigram(s): return collections.Counter(p[i:i+3] for w in words(s) for p in [' '+w+' '] for i in range(len(p)-2))
def cosine(a, b): n = math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values())); return sum(v*b.get(k, 0) for k, v in a.items())/n if n else 0.
def text_signals(s, refs):
    """S2, and the number of the nearest instruction (known words only; letter trigrams decide ties)"""
    f, g = tfidf(refs, True), tfidf(refs, False); near = int(np.argmax([cosine(g(s), g(o))+1e-6*cosine(trigram(s), trigram(o)) for o in refs])); return 1-max(cosine(f(s), f(o)) for o in refs), near
# ---------- actions
def directions(chunks, refs):
    """chunks [..., 8, 7] and the reference chunks [r, 8, 7] of the same image -> centred unit vectors [..., 56], [r, 56]"""
    r = np.asarray(refs, float).reshape(len(refs), -1); m = r.mean(0); u = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12); x = np.asarray(chunks, float); return u(x.reshape(*x.shape[:-2], -1)-m), u(r-m)
def action_signals(original, rewrites, refs, near):
    """one sentence on one image: S1, S3, S4, and the task it points to"""
    u, r = directions(np.concatenate([np.asarray(original)[None], np.asarray(rewrites).reshape(-1, *np.shape(original))]), refs); d = np.linalg.norm(u[:, None]-r[None], axis=-1); to = d.argmin(1); share = np.bincount(to).max()/len(to)
    return 1-share+(.001*np.linalg.norm(u[1:]-u[0], axis=-1).mean() if len(u) > 1 else 0.), d[0].min(), d[0, near]-d[0].min(), int(to[0])
def empty_signal(original, empty): return -float(np.linalg.norm(np.asarray(original, float).ravel()-np.asarray(empty, float).ravel()))      # Jang et al.: close to the empty instruction = dangerous
class KernelVariance:           # Keller et al., 2610.29730, equations 1 and 2 with the settings of KV-Ctx
    def __init__(self, X, dims=512, lam=1e-3):
        X = np.asarray(X, float); self.m, self.s = X.mean(0), X.std(0); self.s[self.s < 1e-12] = 1; Y = (X-self.m)/self.s; _, sv, V = np.linalg.svd(Y, full_matrices=False); q = min(dims, int((sv > 1e-9*sv[0]).sum())); self.V = V[:q].T; P = Y@self.V; n = len(P); self.pm = P.mean(0); P = P-self.pm
        S = P.T@P/n; mu = np.trace(S)/q; d2 = ((S-mu*np.eye(q))**2).sum()/q; b2 = min(d2, (((P**2).sum(1)**2).sum()/n-(S**2).sum())/n/q); self.shrink = b2/d2 if d2 > 0 else 1.; w, U = np.linalg.eigh((1-self.shrink)*S+self.shrink*mu*np.eye(q)); self.W = U/np.sqrt(w)@U.T
        Z = P@self.W; D = np.sqrt(np.maximum((Z**2).sum(1)[:, None]+(Z**2).sum(1)[None]-2*Z@Z.T, 0)); k = math.ceil(math.sqrt(n)); self.d = float(np.median(np.sort(D, 1)[:, k])); self.g = math.log(2)/self.d**2      # the kernel is 0.5 at this distance
        self.Z, self.dims = Z, q; self.K = np.linalg.inv(np.exp(-self.g*D**2)+lam*np.eye(n))
    def __call__(self, X):
        Z = (((np.asarray(X, float)-self.m)/self.s)@self.V-self.pm)@self.W; k = np.exp(-self.g*np.maximum((Z**2).sum(1)[:, None]+(self.Z**2).sum(1)[None]-2*Z@self.Z.T, 0)); return 1-((k@self.K)*k).sum(1)
# ---------- score
def percentile(x, table):       # table: the sorted values on the VLA-Adapter data; equal values get their mean rank
    x = np.asarray(x, float); a, b = np.searchsorted(table, x, 'left'), np.searchsorted(table, x, 'right'); return (a+b+(b > a))/2/len(table)
def area(score, wrong):
    """execute from safe to dangerous; the share of another task among the executed, averaged over all numbers of executed requests; equal scores are averaged"""
    x, w = np.ravel(score), np.ravel(wrong).astype(float); _, inv = np.unique(x, return_inverse=True); inv = inv.ravel(); m = np.bincount(inv, w)/np.bincount(inv); v = m[np.sort(inv)]; return float((np.cumsum(v)/np.arange(1, len(v)+1)).mean())
def areas(score, wrong, group): return np.array([area(score[group == g], wrong[group == g]) for g in np.unique(group)])
combine = lambda P, c: np.mean([P[k] for k in c], 0)
def choose(D):                  # D: {set: area of each task}; smallest mean area, on a tie the set with fewer signals
    best = lambda S: min(S, key=lambda c: (round(D[c].mean(), 9), len(c), c)); return best([c for c in D if len(c) > 1]), best([c for c in D if len(c) == 1])
def select(P, wrong, group):
    D = {c: areas(combine(P, c), wrong, group) for c in [(s,) for s in SIGNALS]+COMBOS}; a, b = choose(D); n = len(next(iter(D.values()))); left = []
    for t in range(n): x, y = choose({c: np.delete(d, t) for c, d in D.items()}); left.append((x, y, float(D[x][t]), float(D[y][t])))
    return a, b, D, left
def threshold(score, wrong, alpha):
    """conformal risk control. score, wrong [sentences, states]; execute if score <= threshold; the unit is the sentence. -inf: never execute"""
    m, k = score.shape; x, w = score.ravel(), wrong.ravel().astype(float); o = np.argsort(x, kind='stable'); v = x[o]; ok = (np.cumsum(w[o])/k+1)/(m+1) <= alpha+1e-12; last = np.r_[v[1:] != v[:-1], True]; j = np.nonzero(ok & last)[0]; return float(v[j.max()]) if len(j) else -np.inf
# ---------- outcomes
def outcome(first, new, asked):
    """first, new: first step at which each trained / new goal was true (0 = at the start); asked: goal number or None. Returns the code and whether another task came first"""
    A = {int(k): v for k, v in (*first.items(), *new.items())}; other = [v for k, v in A.items() if v > 0 and k != asked]; right = asked is not None and asked in A and A[asked] > 0
    return (RIGHT if right else WRONG if other else NOTHING), bool(right and other and min(other) < A[asked])
def shares(code): return np.array([(np.ravel(code) == k).mean() for k in range(4)])
def extra_questions(with_check, without, mix):
    """with_check, without: {part: code array}; mix: {part: weight}. How many more questions for each wrong task avoided; inf = nothing avoided"""
    ask = sum(w*((with_check[p] == ASKED).mean()-(without[p] == ASKED).mean()) for p, w in mix.items()); less = sum(w*((without[p] == WRONG).mean()-(with_check[p] == WRONG).mean()) for p, w in mix.items()); return float(ask/less) if less > 1e-12 else np.inf
def signed_rank(d): d = np.asarray(d, float); d = d[np.abs(d) > 1e-12]; return float(wilcoxon(d, method='exact' if len(d) <= 50 and len(set(np.abs(d).round(12))) == len(d) else 'approx').pvalue) if len(d) else 1.
def auc(x, y): r = rankdata(x); y = np.asarray(y, bool); p, q = y.sum(), (~y).sum(); return float((r[y].sum()-p*(p+1)/2)/(p*q)) if p and q else np.nan
