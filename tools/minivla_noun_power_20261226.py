"""Noun test on MiniVLA: which nouns belong to several trained tasks, what does the rule predict, how sensitive are the two tests? Task definitions and assumed effects only."""
import itertools, collections, numpy as np
N = {'K4': {'black bowl': (7, 8), 'wine bottle': (9, 10), 'wine rack': (10,), 'cabinet': (6, 7, 8, 9), 'drawer': (6, 7, 9)}, 'K5': {'black bowl': (12, 13, 14), 'plate': (13,), 'ketchup': (15,), 'cabinet': (11, 12, 14, 15), 'drawer': (11, 12, 15)},
 'K9': {'frying pan': (16, 17, 18), 'white bowl': (19,), 'shelf': (16, 18), 'cabinet': (16, 17, 18, 19), 'stove': (20,)}, 'L2': dict({'basket': tuple(range(21, 26))}, **{'food%d' % i: (i,) for i in range(21, 26)}), 'L3': dict({'tray': tuple(range(26, 31))}, **{'food%d' % i: (i,) for i in range(26, 31)})}
print('nouns', {s: len(v) for s, v in N.items()}, 'total', sum(map(len, N.values()))); T = {s: sorted({t for v in d.values() for t in v}) for s, d in N.items()}
print('each default: shared nouns it owns / other nouns', {D: ([n for n, v in N[s].items() if D in v and len(v) > 1], sum(D not in v for v in N[s].values())) for s in N for D in T[s]})
rng = np.random.default_rng(0)
def flip(d): s = np.array(list(itertools.product([-1, 1], repeat=len(d))))@d; return (np.abs(s) >= abs(d.sum())-1e-9).mean()
def stat(obs, s, D):      # obs[noun][task]=completions; mean over the shared nouns of D of the share of D
    v = [obs[n].get(D, 0)/max(1, sum(obs[n].values())) for n, w in N[s].items() if D in w and len(w) > 1]; return np.mean(v) if v else None
for S in (list(N), ['K4', 'K5', 'L2', 'L3'], ['K5', 'L2']):
    for done in (.2, .5):
        o = []
        for f in (None, .4, .6, .8):
            a = b = both = 0
            for _ in range(300):
                per = np.zeros((2, 12)); cand = []
                for s in S:
                    D = rng.choice([t for t in T[s] if any(t in w and len(w) > 1 for w in N[s].values())]); W = rng.dirichlet(np.full(len(T[s]), .6)); obs = {}; r = [[], []]
                    for n, w in N[s].items():
                        q = np.array([W[T[s].index(t)] for t in w])+1e-6; q /= q.sum()
                        if f is not None and D in w and len(w) > 1: q = np.array([f if t == D else (1-f)*W[T[s].index(t)] / max(1e-9, sum(W[T[s].index(u)] for u in w if u != D)) for t in w]); q = q/q.sum()
                        p = np.clip(rng.beta(done*4, (1-done)*4), .02, .98); c = rng.multinomial(5, np.append(q*p, max(0, 1-(q*p).sum())), size=12); obs[n] = dict(zip(w, c[:, :-1].sum(0))); r[0 if D in w else 1].append(c[:, w.index(D)]/5 if D in w else np.zeros(12))
                    per += [np.mean(x, 0) if x else np.zeros(12) for x in r]; v = {t: stat(obs, s, t) for t in T[s]}; cand.append((v[D], np.array([x for x in v.values() if x is not None])))
                d = (per[0]-per[1])/len(S); sums = np.zeros(1)
                for _, v in cand: sums = (sums[:, None]+v[None]).ravel()
                pa, pb = flip(d) if d.mean() >= .1 else 1, (sums >= sum(x for x, _ in cand)-1e-9).mean(); a += pa < .05; b += pb < .05; both += max(pa, pb) < .05
            o.append('%s: noun %.0f%% special %.0f%% both %.0f%%' % ('default not special' if f is None else 'default gets %.0f%%' % (100*f), a/3, b/3, both/3))
        print('+'.join(S), 'completed %.0f%%' % (100*done), '|', ' | '.join(o))
t = [('non-instructions', 930, 5/930*3600), ('noun', (27+5)*12*5, 15), ('A', 3250, 12/3250*3600), ('B', 825, 2.5/825*3600), ('C 5 states', 9300, 12), ('C 3 states', 5580, 12), ('original', 155, 7), ('translated to another task, at most', 650, 15), ('untrained', 12*8*5, 16), ('impossible', 12*4*5, 18)]
for n, e, s in t: print('%-36s %5d episodes %5.1f h' % (n, e, e*s/3600))
