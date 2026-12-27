"""Independent recomputation of tests 1-3 with plain loops, plus three questions asked AFTER seeing the results (exploratory)."""
import json, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
z = np.load('reports/default_explanation_20261223/para_chunks.npz'); E, F, T = z['E'], z['frame'], z['task']; ref = np.load('reports/para_prediction_20261222/reference_frames.npz')['E']; emp = np.load('reports/default_explanation_20261223/empty_chunks.npz')['E'][:, 0]
ps = np.load('reports/para_prediction_20261222/per_sentence.npz'); s = np.load('reports/para_prediction_20261222/sims.npz'); row = {k: i for i, k in enumerate(s['key'])}; sim = np.array([s['B'][row[k], -1, t] for k, t in zip(z['key'], T)]); fail = ps['Y_fail']; perf = ps['Y_perf']
sd = np.sqrt(((ref-ref.mean((0, 1, 2)))**2).mean((0, 1, 2))); print('sd per dimension', sd.round(3)); D = lambda a, b: float(np.sqrt((((a-b)/sd)**2).mean())); n = len(T)
e, near, mean, five = (np.zeros(n) for _ in range(4))
for i in range(n):
    c = []
    for j in range(5):
        x, f, t = E[i, j], F[i, j], T[i]; o = ref[f, t]; c.append([1-D(x, emp[f])/D(o, emp[f]), 1-D(x, ref[f].mean(0))/D(o, ref[f].mean(0))]+[np.nan if k == t else 1-D(x, ref[f, k])/D(o, ref[f, k]) for k in range(10)])
    c = np.mean(c, 0); e[i], mean[i], near[i], five[i] = c[0], c[1], np.nanmax(c[2:]), c[7]
print('test 1 mean within-task Spearman %.3f' % np.mean([spearmanr(sim[T == t], e[T == t])[0] for t in range(10)]))
print('test 2 failed: empty %.3f mean of ten %.3f nearest other %.3f' % tuple(np.mean([v[fail & (T == t)].mean() for t in range(10)]) for v in (e, mean, near)))
A = lambda v: np.mean([mannwhitneyu(v[fail & (T == t)], v[~fail & (T == t)])[0]/((fail & (T == t)).sum()*(~fail & (T == t)).sum()) for t in range(10)]); print('test 3 AUC empty %.3f nearest other %.3f' % (A(e), A(near)))
print('\nEXPLORATORY'); d = np.array([[D(emp[f], ref[f, k]) for k in range(10)] for f in range(97)]); print('a) empty chunk: distance to each original', d.mean(0).round(2), '| nearest original per frame', np.bincount(d.argmin(1), minlength=10)); oo = np.array([[D(ref[f, 5], ref[f, k]) for k in range(10)] for f in range(97)]); print('   task-5 chunk to each original', oo.mean(0).round(2))
k = (perf == 5) & (T != 5); m = fail & (perf != 5) & (T != 5); print('b) closeness to empty / to task 5 / to nearest: default sentences %.2f %.2f %.2f, other failures %.2f %.2f %.2f, successes %.2f %.2f %.2f' % tuple(v[q].mean() for q in (k, m, ~fail & (T != 5)) for v in (e, five, near)))
use = [t for t in range(10) if (k & (T == t)).sum() >= 10 and (m & (T == t)).sum() >= 10]; print('   among failures, AUC default vs other failures (tasks %s): empty %.2f, task 5 %.2f, own-instruction dissimilarity %.2f' % (use, *[np.mean([mannwhitneyu(v[k & (T == t)], v[m & (T == t)])[0]/((k & (T == t)).sum()*(m & (T == t)).sum()) for t in use]) for v in (e, five, -sim)]))
ep = [json.loads(l) for l in open('reports/default_task_20261222/episodes.jsonl')]; ep = [r for r in ep if r['instruction'] == 'empty' and not any(v > 0 for v in r['goal_first_tick'].values())]; import collections
print('c) empty instruction, nothing completed (%d episodes), movable objects moved >3 cm:' % len(ep), collections.Counter('+'.join(sorted(o for o, v in r['moved_m'].items() if v > .03)) or 'nothing' for r in ep))
