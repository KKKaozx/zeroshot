"""Supplementary test over all seeds without the ten-episode threshold. Rules: reports/ten_seed_default_20261223/SUPPLEMENT_SOFT_TEST.md
  --fake own|shared|noise|null ;  --empty DIR --para DIR -> soft_test.json"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import ten_seed_default_20261223 as a

def score(c, e):
    """c [seed, own task, destination], e [seed, task] completions without an instruction -> S[i, j]"""
    q = e+.5; S = np.zeros((len(c), len(e))); n = c.sum((1, 2))
    for t in range(10): w = q.copy(); w[:, t] = 0; w /= w.sum(1, keepdims=True); S += c[:, t]@w.T
    return S/np.maximum(n, 1)[:, None]
def soft(para, emp, n=10000, seed=0):
    use = [s for s in sorted(para) if s in emp and sum(emp[s]) >= 5 and len(para[s]) >= 5]; out = {'seeds': use, 'left out': [s for s in sorted(para) if s not in use]}
    if len(use) < 5: return dict(out, verdict='undecided')
    c = a.table({s: para[s] for s in use}); S = score(c, np.array([emp[s] for s in use], float)); w = c.sum((1, 2)); m = len(use); i = np.arange(m); tot = S.sum(1)
    f = lambda P: ((S[i, P]-(tot-S[i, P])/(m-1))*w).sum(-1)/w.sum(); rng = np.random.default_rng(seed); o = float(f(i)); q = f(np.stack([rng.permutation(m) for _ in range(n)])); p = float((1+(abs(q) >= abs(o)-1e-12).sum())/(1+n))
    return dict(out, episodes=int(w.sum()), own=float((S[i, i]*w).sum()/w.sum()), others=float((((tot-S[i, i])/(m-1))*w).sum()/w.sum()), difference=o, p=p, verdict='supported' if o > 0 and p < .05 else 'not supported', by_seed={s: dict(episodes=int(w[k]), own=float(S[k, k]), others=float((tot[k]-S[k, k])/(m-1))) for k, s in enumerate(use)})
def smallest_p(d):
    """smallest p the main permutation test can reach: every distinct arrangement of the defaults is equally likely"""
    d = [x for x in d if x is not None]; return math.prod(math.factorial(d.count(x)) for x in set(d))/math.factorial(len(d)) if d else None
def both(PA, E, c):
    S = [s for s in a.SEEDS if (c, s) in PA and (c, s) in E]; para = {s: [(e['task'], g) for e in PA[c, s] if not e['success'] and (g := a.earliest(e['first_tick'], e['task'])) >= 0] for s in S}
    D = {s: a.default_of([(a.earliest(e['first_tick']), {int(k) for k, v in e['first_tick'].items() if v > 0}) for e in E[c, s]]) for s in S}; emp = {s: D[s][1].tolist() for s in S}; r = {'all seeds': soft(para, emp), 'without seed 51': soft({s: v for s, v in para.items() if s != 51}, emp)}
    r['smallest p of the main test'] = smallest_p([D[s][0] for s in S if para[s]]); return r

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fake'); ap.add_argument('--empty', type=Path); ap.add_argument('--para', type=Path); x = ap.parse_args()
    if x.fake == 'null':        # realistic counts, destinations shared by all seeds and unrelated to the seed's own empty distribution
        rate = {True: 0, False: 0}; tot = [20, 20, 40, 20, 7, 9, 71, 23, 19, 260]
        for r in range(300):
            g = np.random.default_rng(r); emp = {s: np.bincount(g.choice(10, k, p=g.dirichlet([.3]*10)), minlength=10).tolist() for s, k in zip(a.SEEDS, tot)}; sh = g.dirichlet([.5]*10)
            pa = {s: [(int(t), int(d)) for t, d in zip(g.integers(0, 10, 60), g.choice(10, 60, p=g.dirichlet(20*sh+.01))) if t != d] for s in a.SEEDS}; q = soft(pa, emp, n=1000, seed=r); rate[True] += q['p'] < .05; rate[False] += q['verdict'] == 'supported'
        print('null, 300 runs: p < 0.05 in %d (15 expected), of these in the predicted direction %d' % (rate[True], rate[False]))
    elif x.fake:
        E, PA, _ = a.fake(x.fake, np.random.default_rng(1), rate=.05); q = both(PA, E, 'none'); print(x.fake, {k: q['all seeds'].get(k) for k in ('verdict', 'episodes', 'own', 'others', 'p')}, '| without 51:', q['without seed 51']['verdict'], '| smallest p main', q['smallest p of the main test'])
    else:
        E, PA, miss = a.load(x.empty, x.para); r = {c: both(PA, E, c) for c in ('none', 'paraphrase')}; r['missing'] = miss; (a.O/'soft_test.json').write_text(json.dumps(r, indent=1), encoding='utf-8'); print(json.dumps(r, indent=1))
