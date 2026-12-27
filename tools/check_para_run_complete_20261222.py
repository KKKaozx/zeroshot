"""Completeness only. Prints no success, failure, performed task or episode length, and computes no margin.
Usage: python tools/check_para_run_complete_20261222.py [number of files read in full]"""
import collections, glob, hashlib, json, os, random, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R/'reports/formal_vla_para_20261220'; A = R/'deployment/vla_adapter_para_v1'
sys.path.insert(0, str(A)); import evaluate_para as ev
items = ev.plan('full'); want = {'%s:%d' % (ids[0], s): (t, s, x, ids) for t, x, ids in items for s in range(5)}
rows, bad, dup = {}, collections.Counter(), 0
for f in sorted(O.glob('state*_task*.jsonl')):
    for line in f.read_text(encoding='utf-8').splitlines():
        try: r = json.loads(line)
        except ValueError: bad['broken line'] += 1; continue
        dup += r['key'] in rows; rows[r['key']] = r
        w = want.get(r['key'])
        if w is None: bad['unexpected key'] += 1; continue
        if (r['task_id'], r['state'], r['text'], r['ids']) != w or f.stem != 'state%d_task%d' % (w[1], w[0]): bad['wrong task, state or text'] += 1
        if type(r['success']) is not bool or not 1 <= r['ticks'] <= 300 or len(r['moved_m']) != 4 or len(r['fixture_moved']) != 2: bad['invalid field'] += 1
        if r['success'] != (str(r['task_id']) in r['goal_first_tick']): bad['success flag and goal log disagree'] += 1
print('sentences', len(items), '| episodes expected', len(want), '| found', len(rows), '| missing', len(set(want)-set(rows)), '| repeated', dup, '| problems', dict(bad))
print('per state', [sum(k.endswith(':%d' % s) for k in rows) for s in range(5)])
S = json.loads((O/'settings.json').read_text(encoding='utf-8'))
for k, n in (('para_texts_sha256', 'para_texts.json'), ('ambiguous_list_sha256', 'ambiguous_list.json')): print(n, 'unchanged since the start:', hashlib.sha256((A/n).read_bytes()).hexdigest() == S[k])
paths = {r['repr'] for r in rows.values()}; disk = {p.relative_to(O).as_posix() for p in O.glob('repr/state*_task*/*.npz')}
print('files named', len(paths), '| on disk', len(disk), '| missing', len(paths-disk), '| extra', len(disk-paths), '| temporary', len(list(O.glob('repr/**/tmp_*'))))
def head(p):
    try:
        with zipfile.ZipFile(O/p) as z: return sorted(z.namelist()) == ['C.npy', 'D.npy', 'E.npy', 'ids.npy', 'images.npy', 'state.npy'] and os.path.getsize(O/p) > 2e6
    except Exception: return False
images = {p.stem for p in (O/'repr/first_images').glob('*.npy')}
def full(p):
    try:
        z = np.load(O/p); C, D, E = z['C'], z['D'], z['E']   # reading also checks the CRC of each array
        return C.shape[0] == 25 and C.shape[1] == len(z['ids']) and C.shape[2] == 896 and D.shape == (25, 64, 896) and E.shape == (8, 7) and all(np.isfinite(x).all() for x in (C, D, E)) and set(z['images'].tolist()) <= images
    except Exception: return False
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; pick = random.Random(0).sample(sorted(paths & disk), min(n, len(paths & disk)))
with ThreadPoolExecutor(6) as e: h = list(e.map(head, sorted(paths & disk))); g = list(e.map(full, pick))
print('files opened', len(h), 'unreadable', h.count(False), '| read in full', len(g), 'wrong shape, not finite or image missing', g.count(False))
print('language files (place B)', len(list(O.glob('repr/language/*'))))
