"""Integrity only: are the half-precision representations finite, and how much space will the run need? Computes no margin and reads no outcome."""
import glob, os, random, numpy as np
from concurrent.futures import ThreadPoolExecutor
f = glob.glob('reports/formal_vla_para_20261220/repr/state*_task*/*.npz'); s = [os.path.getsize(x) for x in f]
random.seed(0); pick = random.sample(f, 400)
def look(p):
    z = np.load(p); return all(np.isfinite(z[k]).all() for k in 'CDE'), max(float(np.abs(z[k]).max()) for k in 'CD')
with ThreadPoolExecutor(4) as e: r = list(e.map(look, pick))
print('files', len(f), 'mean MB %.2f' % (np.mean(s)/1e6), 'whole run GB %.1f' % (np.mean(s)*19490/1e9), 'sampled', len(r), 'all finite', all(x[0] for x in r), 'largest value %.0f of 65504' % max(x[1] for x in r))
