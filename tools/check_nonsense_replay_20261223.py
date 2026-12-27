"""用示范动作代替模型输出，核对空指令评测程序记录的"做成了哪个任务"和"哪个物体最先动"。用法：python 本文件 <任务号...>"""
import sys, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]; N = R/'deployment/libero_nonsense_default_v1'; sys.path[:0] = [str(N), str(N/'code'), str(N/'vendor')]; sys.dont_write_bytecode = True
import h5py, numpy as np, torch
import evaluate_nonsense as ev, native_data
tasks = sys.argv[1:]; OUT = R/('reports/ten_seed_default_20261223/nonsense_replay_'+'_'.join(tasks))
ev.STATES = [0]; ev.FRAME_STATES = [0]; ev.NON = ['', 'do something', 'xxx']; ev.PARA_STATES = 1; rows = {r['task_id']: r for r in ev.four.read(N/'eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'}
cur = {}
def load(tid):
    with h5py.File('F:/LIBERO/libero_goal/%s_demo.hdf5' % rows[tid]['task'], 'r') as h: cur.update(a=h['data/demo_0/actions'][()], s=h['data/demo_0/states'][0], call=0)
order = iter([int(t) for t in tasks]); plan0 = ev.episode_plan
def plan(suite, tid, smoke): load(tid); return plan0(suite, tid, smoke)[:1]
ev.episode_plan = plan
ev.four.sample_with_noise = lambda m, c, n: torch.zeros(len(c), 16, 7)
def decode(x, norm):
    k = cur['call']*4; cur['call'] += 1; a = cur['a'][k:k+16]; a = np.concatenate((a, np.tile([0, 0, 0, 0, 0, 0, cur['a'][-1, 6]], (16-len(a), 1)))).astype(np.float32); return a[None]
native_data.decode_actions = decode
sys.path.insert(0, str(R/'training_cache/libero_author_8f1084e'))
import os; cfg = OUT/'_libero_config/libero_goal_none_s42'; cfg.mkdir(parents=True, exist_ok=True); os.environ['LIBERO_CONFIG_PATH'] = str(cfg)
b = R/'training_cache/libero_author_8f1084e/libero/libero'; (cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=b, bddl_files=b/'bddl_files', init_states=b/'init_files', assets=b/'assets', datasets=cfg).items()))
os.environ.setdefault('MUJOCO_GL', 'glfw')
from libero.libero.envs import OffScreenRenderEnv
old = OffScreenRenderEnv.set_init_state; OffScreenRenderEnv.set_init_state = lambda self, s: old(self, cur['s'])
sys.argv = ['x', '--runs-root', str(R/'reports/libero_four_conditions_smoke_20261112/chunk_v2/straight'), '--output-root', str(OUT), '--names', 'libero_goal_none_s42', '--parallel', '1', '--tasks', *tasks]
try: ev.main()
except ValueError as e: print('stopped:', e)
for t in tasks:
    p = OUT/'libero_goal_none_s42'/('task_%s.json' % t)
    if p.exists():
        d = json.loads(p.read_text(encoding='utf-8')); e = d['episodes'][0]; print('REPLAY', t, rows[int(t)]['task'], '| success', e['success'], 'ticks', e['ticks'], 'first_tick', e['first_tick'], '| moved', e['first_moved_tick'], '| mismatches', d['goal_check_mismatches'])
