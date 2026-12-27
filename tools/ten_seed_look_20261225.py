"""Exploratory, written after seeing results.json: which sentences the wrong-task episodes come from, and whether the text-nearest task names the destination."""
import importlib.util, json, sys, collections
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; s_ = importlib.util.spec_from_file_location('a', R/'tools/ten_seed_default_20261223.py'); a = importlib.util.module_from_spec(s_); s_.loader.exec_module(a)
E, PA, _ = a.load(a.O/'cluster_20261224/libero-empty-default-v1', a.O/'cluster_20261225'); Z = np.load(a.O/'nearest_B.npz'); NB, SIM = Z['near'], Z['sim']
T = {r['task_id']: r['texts'] for r in a.read(R/'deployment/libero_empty_default_v1/eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'}
for c in ('none', 'paraphrase'):
    ok = np.mean([e['success'] for s in a.SEEDS for e in PA[c, s]]); M = np.zeros((10, 10, 5, 10), int); F = np.zeros((10, 10, 5), int)   # seed, task, wording, destination
    for i, s in enumerate(a.SEEDS):
        for e in PA[c, s]:
            if not e['success']:
                F[i, e['task'], e['text']-1] += 1; g = a.earliest(e['first_tick'], e['task'])
                if g >= 0: M[i, e['task'], e['text']-1, g] += 1
    tot = M.sum(); near = sum(M[:, t, k, NB[t, k]].sum() for t in range(10) for k in range(5)); print('\n==', c, 'success %.1f%%' % (100*ok), 'failed', F.sum(), 'did another task', tot, 'nearest at B named %d (%.0f%%)' % (near, 100*near/tot), '| destinations', {a.TASK[g]: int(v) for g, v in enumerate(M.sum((0, 1, 2))) if v})
    for t, k in sorted(((t, k) for t in range(10) for k in range(5)), key=lambda q: -M[:, q[0], q[1]].sum()):
        n = M[:, t, k].sum()
        if n >= 3: print('%3d of %3d failed | %s: %-75s | nearest %s (%.2f) own %.2f | went to %s | seeds with any %d' % (n, F[:, t, k].sum(), a.TASK[t], T[t][k+1], a.TASK[NB[t, k]], np.sort(SIM[t, k])[-1], float('nan'), {a.TASK[g]: int(v) for g, v in enumerate(M[:, t, k].sum(0)) if v}, (M[:, t, k].sum(1) > 0).sum()))
    acc = np.array([[M[:, t, k, NB[t, k]].sum()/max(M[:, t, k].sum(), 1) for k in range(5)] for t in range(10)]); w = M.sum((0, 3)) > 0; print('sentences with any', w.sum(), 'mean per sentence accuracy of nearest %.2f' % acc[w].mean(), 'of always cabinet %.2f' % np.mean([M[:, t, k, 5].sum()/M[:, t, k].sum() for t in range(10) for k in range(5) if w[t, k]]))
    print('nearest-B task over the 50 sentences', {a.TASK[g]: int(v) for g, v in enumerate(np.bincount(NB.ravel(), minlength=10)) if v})
    top = np.unravel_index(M.sum((0, 3)).argmax(), (10, 5)); print('without the largest sentence', top, ': nearest named', near-M[:, top[0], top[1], NB[top]].sum(), 'of', tot-M[:, top[0], top[1]].sum())
    # within own task: always the modal nearest of that task
    print('by own task: n, destinations', {a.TASK[t]: (int(M[:, t].sum()), {a.TASK[g]: int(v) for g, v in enumerate(M[:, t].sum((0, 1))) if v}) for t in range(10) if M[:, t].sum()})
