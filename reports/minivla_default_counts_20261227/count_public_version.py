"""Exploratory: demonstrations per LIBERO-90 task in a public version made with the same script as the OpenVLA data (jesbu1/libero_90_*).
Shared instructions are assigned to scenes by the no-op-filtered length of the original demonstrations; check with the HDF5 file sizes."""
import json, glob, re, os, collections
import numpy as np, h5py
R = 'D:/ntu_related/dissertation/Zero_shot/reports/minivla_default_counts_20261227/'
def noop(a, p): return np.linalg.norm(a[:-1]) < 1e-4 and (p is None or a[-1] == p[-1])
L = {}
for f in sorted(glob.glob('F:/LIBERO/libero_90/*_demo.hdf5')):
    n = os.path.basename(f)[:-10]; L[n] = []
    with h5py.File(f, 'r') as h:
        for d in h['data'].values():
            k = 0; p = None
            for a in d['actions'][()]:
                if noop(a, p): continue
                k += 1; p = a
            L[n].append(k)
lang = lambda n: re.sub(r'^[A-Z_]+SCENE\d+_', '', n).replace('_', ' ')
E = collections.defaultdict(list)
for l in open(R+'public_meta/lerobot_episodes.jsonl', encoding='utf-8'): e = json.loads(l); E[e['tasks'][0]].append(e['length'])
by = collections.defaultdict(list); [by[lang(n)].append(n) for n in L]
print('instructions only in one list:', set(E) ^ set(by))
size = {os.path.basename(x['path'])[:-10]: x['size'] for x in json.load(open(R+'public_meta/hdf5_tree.json')) if x['path'].endswith('.hdf5')}
out = {}; amb = 0; un = 0
for g, names in by.items():
    pool = collections.Counter(E[g]); have = {n: collections.Counter(L[n]) for n in names}; lo = dict.fromkeys(names, 0); hi = dict.fromkeys(names, 0); fr = dict.fromkeys(names, 0)
    for v, k in pool.items():
        c = {n: have[n][v] for n in names if have[n][v]}; tot = sum(c.values())
        if tot < k: un += k - tot; k = tot
        for n in c:
            a, b = max(0, k-(tot-c[n])), min(k, c[n]); lo[n] += a; hi[n] += b; amb += b-a; fr[n] += v*(a+b)/2
    for n in names: out[n] = dict(low=lo[n], high=hi[n], frames=fr[n], size=size.get(n))
print('episodes', sum(map(len, E.values())), 'without a matching length', un, 'range width summed', amb, 'low', sum(o['low'] for o in out.values()), 'high', sum(o['high'] for o in out.values()))
ex = [n for n in out if out[n]['low'] == out[n]['high'] and out[n]['size']]
A = np.array([[out[n]['frames'], out[n]['low']] for n in ex]); y = np.array([out[n]['size'] for n in ex], float); co = np.linalg.lstsq(A, y, rcond=None)[0]
print('bytes per frame %.0f, per demo %.0f, largest relative error of the size %.4f over %d exact tasks' % (co[0], co[1], np.abs(A@co/y-1).max(), len(ex)))
for s in ('KITCHEN_SCENE4', 'KITCHEN_SCENE5', 'KITCHEN_SCENE9', 'LIVING_ROOM_SCENE2'):
    print(s)
    for n in L:
        if n.startswith(s+'_'): o = out[n]; print('  %-70s %d-%d  size says %.1f frames, matched %.0f' % (lang(n), o['low'], o['high'], (o['size']-co[1]*(o['low']+o['high'])/2)/co[0], o['frames']))
json.dump(out, open(R+'public_version_counts.json', 'w'), indent=1)
