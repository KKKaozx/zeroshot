"""Design numbers: between-seed spread of the 'on top of' effect in the existing ten seeds, power for 10 paired runs. No new policy result."""
import json, sys, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'tools')); import phrase_test_analysis_20261225 as a
P = {}
for c in ('none', 'paraphrase'):
    x = []
    for s in range(42, 52):
        r = []
        for t, k in ((4, 1), (3, 3)):
            d = json.loads((R/('reports/ten_seed_default_20261223/cluster_20261225/libero_goal_%s_s%d/task_%d.json' % (c, s, t))).read_text(encoding='utf-8')); assert 'on top of' in d['texts'][k]
            to = lambda w: np.mean([a.performed(t, e['success'], e['first_tick']) == 5 for e in d['episodes'] if (e['text'] == k) == w and e['kind'] == 'paraphrase']); r.append(to(True)-to(False))
        x.append(r)
    P[c] = x = np.array(x); print(c, 'stove per seed', (100*x[:, 0]).round().astype(int).tolist(), 'mean %.0f sd %.0f' % (100*x[:, 0].mean(), 100*x[:, 0].std(ddof=1)), '| plate', (100*x[:, 1]).round().astype(int).tolist(), 'mean %.0f sd %.0f' % (100*x[:, 1].mean(), 100*x[:, 1].std(ddof=1)))
rng = np.random.default_rng(0)
for name, sd in (('on top of', (.12, .2, .28)), ('markers', (.03, .06))):
    for s in sd:
        o = []
        for g in ((0, .1, .2, .3, .4) if name == 'on top of' else (0, .03, .05, .08, .12)):
            w = 0
            for _ in range(400): d = rng.normal(g, s*2**.5, 10); w += a.signed_rank(d) < .05/3 and d.mean() > .05
            o.append('%d pts %d%%' % (100*g, w/4))
        print(name, 'run-to-run sd %.2f' % s, o)
