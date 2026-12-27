"""NONSENSE_NOTES.md section 2: closeness of each own test paraphrase to the empty instruction, and distance to the own original, at the adapter output; AUC for failure within task. States 0-24."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; s_ = importlib.util.spec_from_file_location('a', R/'tools/ten_seed_default_20261223.py'); a = importlib.util.module_from_spec(s_); s_.loader.exec_module(a)
E, PA, _ = a.load(a.O/'cluster_20261224/libero-empty-default-v1', a.O/'cluster_20261225'); N = a.O/'cluster_20261224/libero-nonsense-default-v1'; out = {}
for c in ('none', 'paraphrase'):
    A = []; CL = []
    for s in a.SEEDS:
        f = np.zeros((10, 5, 25), bool)
        for e in PA[c, s]: f[e['task'], e['text']-1, e['init_state']] = not e['success']
        q = []; cl = []
        for t in range(10):
            z = np.load(N/('libero_goal_%s_s%d' % (c, s))/('outputs_%d.npz' % t)); g = z['gram']; assert g.shape == (25, 18, 18) and z['states'].tolist() == list(range(25)); n = np.einsum('sii->si', g); d = np.sqrt(np.maximum(n[:, :, None]+n[:, None]-2*g, 0))
            own = d[:, 13:, 3+t].T; em = 1-(d[:, 13:, 0]/d[:, 3+t, 0][:, None]).T; q.append([np.nan if (x := a.auc(v.ravel(), f[t].ravel())) is None else x for v in (own, em)]); cl.append([em[f[t]].mean() if f[t].any() else np.nan, em[~f[t]].mean() if (~f[t]).any() else np.nan])
        A.append(np.nanmean(q, 0)); CL.append(np.nanmean(cl, 0))
    A = np.array(A); out[c] = dict(auc_own_distance=A[:, 0].tolist(), auc_empty_closeness=A[:, 1].tolist(), p=float(wilcoxon(A[:, 0], A[:, 1]).pvalue)); print(c, 'AUC own distance %.3f, closeness to empty %.3f, own better in %d of 10, p %.3f' % (*A.mean(0), (A[:, 0] > A[:, 1]).sum(), out[c]['p']), '| closeness to empty failed/succeeded', np.mean(CL, 0).round(3))
(a.O/'adapter_auc.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
