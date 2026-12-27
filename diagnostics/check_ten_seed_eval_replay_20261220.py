"""用示教动作代替模型输出，走一遍真正的评测程序，检查成功和"做成别的任务"的记录。
情形 A：任务 3 的场景放任务 3 的示教 → 应成功。情形 B：任务 8 的场景放任务 7 的示教（酒瓶放架子）→ 应失败，并记下做成了任务 7。"""
import json, shutil, sys
from pathlib import Path
import h5py, numpy as np
R = Path('D:/ntu_related/dissertation/Zero_shot'); sys.path.insert(0, str(R / 'deployment/libero_ten_seeds_eval_v1'))
import evaluate_ten_seeds as ev, torch, native_data
OUT = R / 'reports/libero_ten_seeds_eval_check_20261220/replay'
real_load = torch.load
for tid, demo_task, demos in ((3, 'put_the_bowl_on_the_plate', [1, 2]), (8, 'put_the_wine_bottle_on_the_rack', [0, 1])):
    f = h5py.File('F:/LIBERO/libero_goal/%s_demo.hdf5' % demo_task, 'r')
    states = np.stack([f['data/demo_%d/states' % d][0] for d in demos]); acts = [f['data/demo_%d/actions' % d][()] for d in demos]
    torch.load = lambda p, *a, **k: states if str(p).endswith('init') else real_load(p, *a, **k)
    cur = {'ep': -1, 'call': 0}
    ev.episode_plan = lambda s, t, smoke: [{'kind': 'paraphrase', 'text': 1, 'init_state': i, 'episode': i, 'seed': 1 + i} for i in range(2)]
    real_noise = ev.four.episode_noise
    def noise(seed, call, _r=real_noise):
        cur.update(ep=seed - 1, call=call); return _r(seed, call)
    ev.four.episode_noise = noise
    def fake(*_):
        a = acts[cur['ep']][4 * cur['call']:4 * cur['call'] + 16].astype(np.float32)
        pad = np.zeros((16 - len(a), 7), np.float32); pad[:, 6] = acts[cur['ep']][-1, 6]
        return np.concatenate([a, pad])[None]
    native_data.decode_actions = fake
    sys.argv = ['x', '--runs-root', str(R / 'reports/libero_four_conditions_smoke_20261112/chunk_v2/straight'), '--output-root', str(OUT),
                '--names', 'libero_goal_none_s42', '--tasks', str(tid), '--parallel', '1']
    ev.main(); ev.four.episode_noise = real_noise
    d = json.load(open(OUT / 'libero_goal_none_s42' / ('task_%d.json' % tid), encoding='utf-8'))
    for e in d['episodes']: print('RESULT task', tid, 'success', e['success'], 'ticks', e['ticks'], 'first_tick', e['first_tick'], 'end', e['true_at_end'], 'mismatch', d['goal_check_mismatches'])
