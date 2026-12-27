"""Writes synthetic result files in the exact format of the two cluster evaluations (templates: real local smoke outputs), then runs the loader and the analysis."""
import copy, json, sys, io, contextlib
from pathlib import Path
import numpy as np
sys.path.insert(0, 'tools'); import ten_seed_default_20261223 as a
T = Path('training_cache/tmp/fake_ten_seeds'); rng = np.random.default_rng(1); E, PA, _ = a.fake('own', rng)
te = json.loads(Path('reports/default_explanation_20261223/smoke/libero_goal_none_s42/task_3.json').read_text(encoding='utf-8')); tp = json.loads(Path('reports/libero_ten_seeds_eval_check_20261220/new/libero_goal_none_s42/task_3.json').read_text(encoding='utf-8'))
real = np.load('reports/default_explanation_20261223/smoke/libero_goal_none_s42/chunks_3.npz'); print('real smoke chunk file', real['chunks'].shape, real['states'])
base = rng.normal(size=(61, 16, 7)); base[..., 6] = 1
for (c, s) in [(c, s) for c in ('none', 'paraphrase') for s in a.SEEDS]+[(c, s) for c in ('counterfactual', 'combined') for s in a.SEEDS[:3]]:
    if (c, s) == ('paraphrase', 51): continue                                       # one model left out on purpose
    d = T/'empty'/('libero_goal_%s_s%d' % (c, s)); d.mkdir(parents=True, exist_ok=True); (d/'evaluation_settings.json').write_text('{"smoke": false}')
    src = E[(c if c in ('none', 'paraphrase') else 'none', s)]
    for t in range(10):
        eps = [dict(copy.deepcopy(te['episodes'][0]), **{k: v for k, v in e.items() if k != 'scene'}) for e in src if e['scene'] == t]
        if c in ('counterfactual', 'combined'):
            for e in eps: e['eef_path'] = .04
        (d/('task_%d.json' % t)).write_text(json.dumps(dict(te, task_id=t, episodes=eps)), encoding='utf-8')
        X = np.tile(base[None], (25, 1, 1, 1))+rng.normal(0, .05, (25, 61, 16, 7)); np.savez(d/('chunks_%d.npz' % t), states=np.arange(25), chunks=X.astype(np.float32))
    if c in ('none', 'paraphrase'):
        d = T/'para'/('libero_goal_%s_s%d' % (c, s)); d.mkdir(parents=True, exist_ok=True); (d/'evaluation_settings.json').write_text('{"smoke": false}')
        for t in range(10):
            eps = [dict(copy.deepcopy(tp['episodes'][-1]), kind='original', success=False, first_tick={'5': 3})]*50+[dict(copy.deepcopy(tp['episodes'][-1]), **{k: v for k, v in e.items() if k != 'task'}) for e in PA[c, s] if e['task'] == t]
            (d/('task_%d.json' % t)).write_text(json.dumps(dict(tp, task_id=t, episodes=eps)), encoding='utf-8')
A, B, miss = a.load(T/'empty', T/'para'); print('missing (expected: paraphrase s51 twice):', miss); near = a.nearest_B(); S = np.load(a.O/'nearest_B.npz')['sim']; print('nearest task at B per task and wording:\n', near)
r = a.analyse(A, B, near, {k: a.chunk_scores(T/'empty'/('libero_goal_%s_s%d' % k)) for k in A if k in B})
direct = a.analyse(E, PA, near); print('same as without files:', r['none']['test'] == direct['none']['test'], r['none']['test']['verdict'], '| none-model test episodes', r['none']['test']['episodes'], '| paraphrase models provisional', r['paraphrase']['provisional'])
print('still, counterfactual s42', r['empty']['counterfactual_s42']['still'], '| none s42', r['empty']['none_s42']['still']); print('chunks', json.dumps(r['none']['chunks'][42])[:420]); json.dumps(r, default=lambda x: x.item()); print('FILE_TEST_OK')
