"""Independent check of the batch plans and sentence tables (NumPy only, no training)."""
import json, sys, collections, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R/'deployment/libero_training_study_v1'; sys.path[:0] = [str(P)]; import train_study as N
import importlib.util as u; sp = u.spec_from_file_location('old', R/'deployment/libero_ten_seeds_v1/train_four_conditions.py'); O = u.module_from_spec(sp); sp.loader.exec_module(O)
t = np.load(P.parent/'libero_ten_seeds_v1/inputs_libero_goal.npz')['task_id'].astype(int); n = len(t); W = json.loads((P/'protocol.json').read_text(encoding='utf-8'))['sampling_weights']; U = 60000
for s in (42, 47, 51):
    i, a = N.make_plan(n, U, s); oi, _, oa, _ = O.make_plan(n, U, s); assert (i == oi).all() and (a == oa).all()
    for c, w in W.items():
        j = N.reweight(i, t, w, s); q = np.array(w, float)[t]; q /= q.sum(); want = np.bincount(t, q); got = np.bincount(t[j].ravel(), minlength=10)/j.size
        se = np.sqrt(want*(1-want)/j.size); z = np.abs(got-want)/se; cnt = np.bincount(j.ravel(), minlength=n); e = q*j.size
        print(s, c, 'kept %.3f' % (i == j).mean(), 'shares', (100*got).round(1).tolist(), 'max z %.1f' % z.max(), 'chi2/df per frame %.3f' % (((cnt-e)**2/e).sum()/(n-1)), 'bowl share %.1f%%' % (100*got[[1, 3, 4, 5]].sum()), 'frames never drawn %d' % (cnt == 0).sum()); assert z.max() < 4.5
D = json.loads((R/'reports/wording_study_20261225/sentences.json').read_text(encoding='utf-8')); X = json.loads((P/'wording_texts.json').read_text(encoding='utf-8'))
for s in D['training']:
    for k in range(10): assert [X['texts'][q] for q in X['sets'][s][k]] == [D['original'][k]]+D['training'][s][k]
test = {q['text'] for q in D['test']}; assert not test & set(X['texts'])
r = json.loads((P/'runs.json').read_text())['runs']; assert len({q['name'] for q in r}) == 60; print(collections.Counter((q['stage'], q['condition']) for q in r)); print('PLAN CHECK OK')
