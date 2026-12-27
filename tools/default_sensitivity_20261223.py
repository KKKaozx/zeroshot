"""AFTER the results: tests 1-3 with other distance definitions, because the gripper dimension has a standard deviation of only 0.005."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'tools'); import default_analysis_20261223 as da, para_stats_20261222 as st
z = np.load(da.O/'para_chunks.npz'); E, F, T = z['E'], z['frame'], z['task']; ref = np.load(da.OLD/'reference_frames.npz')['E']; emp = np.load(da.O/'empty_chunks.npz')['E'][:, 0]; s = np.load(da.O/'scores.npz'); ps = np.load(da.OLD/'per_sentence.npz'); fail, other = ps['Y_fail'], ps['Y_other']; ok = ~fail; perf = ps['Y_perf']
sd = ref.reshape(-1, 7).std(0); g = np.array([1]*6+[0], bool); allt = list(range(10)); out = {}
print('gripper value: originals %.3f..%.3f, empty %.3f..%.3f, paraphrases 1%%/50%%/99%% %s' % (ref[..., 6].min(), ref[..., 6].max(), emp[..., 6].min(), emp[..., 6].max(), np.percentile(E[..., 6], [1, 50, 99]).round(3)))
for name, dims, scale in (('main (7 dims / sd)', slice(None), sd), ('without gripper / sd', g, sd), ('position only / sd', np.array([1, 1, 1, 0, 0, 0, 0], bool), sd), ('without gripper, not scaled', g, np.ones(7))):
    C, own = da.close(E[..., dims], ref[..., dims], emp[..., dims], F, T, scale[dims]); e, m, o = C[:, 11], C[:, 10], np.nanmax(C[:, :10], 1); r = da.spearman(s['simB'], e, T, allt, n=2000); f = lambda v: np.array([v[fail & (T == t)].mean() for t in allt]); nU = fail & ~other
    a = {k: st.within(v, fail, T, allt) for k, v in (('empty', e), ('nearest other', o), ('mean', m), ('own distance', own))}; k = nU | ok
    out[name] = dict(rho=r['mean'], negative=r['negative'], p=r['p'], closeness=[float(f(v).mean()) for v in (e, m, o)], ci_empty_mean=st.boot(f(e)-f(m)), ci_empty_nearest=st.boot(f(e)-f(o)), auc=a, auc_no_other_task=st.within(e[k], nU[k], T[k], allt), top=float((e > np.fmax(o, m))[fail].mean()))
    q = out[name]; print('%-28s rho %.2f (%d/10 neg) | closeness empty %.2f mean %.2f nearest %.2f | e-mean ci %.2f %.2f, e-near ci %.2f %.2f | AUC %s | no-task %.2f | empty is closest of 11: %.0f%%' % (name, q['rho'], q['negative'], *q['closeness'], *q['ci_empty_mean'], *q['ci_empty_nearest'], {a_: round(b, 2) for a_, b in a.items()}, q['auc_no_other_task'], 100*q['top']))
    D = np.array([[np.sqrt(((((emp[i]-ref[i, k])/scale)[..., dims])**2).mean()) for k in range(10)] for i in range(97)]); print('     empty chunk, nearest original per frame:', np.bincount(D.argmin(1), minlength=10), 'mean distance', D.mean(0).round(2))
(da.O/'sensitivity.json').write_text(json.dumps(out, indent=1))
