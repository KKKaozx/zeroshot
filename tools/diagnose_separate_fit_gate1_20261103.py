import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, 'deployment/separate_fit_v1')
from separate_fit_data import decode_targets
JOBS = {'bridge': 243773, 'fractal': 243775, 'bc_z': 243776, 'language_table': 243777, 'fanuc': 243778}
for ds, job in JOBS.items():
    z = np.load(f'reports/separate_fit_{ds}_{job}/predictions.npz')
    n = json.loads(Path(f'deployment/separate_fit_v1/data/{ds}/normalizer.json').read_text())
    mean = np.asarray(n['train_target_mean'])[-1, :3] if np.ndim(n['train_target_mean']) == 2 else None
    out = {}
    for s in ('train', 'heldout'):
        p = decode_targets(z[f'{s}_predictions'], n)[..., -1, :3]; t = z[f'{s}_targets'][:, -1, :3]
        one = np.linalg.norm(p - t, axis=-1).mean(); avg = np.linalg.norm(p.mean(0) - t, axis=-1).mean()
        nm = np.linalg.norm(t, axis=-1).mean()
        spread = np.linalg.norm(p - p.mean(0), axis=-1).mean()
        out[s] = dict(single=one/nm, mean3=avg/nm, pred_len=np.linalg.norm(p, axis=-1).mean(), true_len=nm, draw_spread=spread)
        if s == 'train':
            pm = p.mean(0); k = float((pm * t).sum() / (pm * pm).sum())
        else:
            out[s]['scaled_mean3'] = np.linalg.norm(k * p.mean(0) - t, axis=-1).mean() / nm; out[s]['k'] = k
    print(ds, {s: {a: round(float(b), 3) for a, b in d.items()} for s, d in out.items()})
