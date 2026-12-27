"""评测包的两项检查（本机，最多 2 个环境）：
1. 十个目标判定：把每个 Goal 任务的示教放进场景回放动作，看十个目标条件里哪些成立（应只有自己的那个，或能解释的重叠）。
2. 速度和内存：每步仿真、十个目标判定、每次模型推理各用多少时间，每个环境占多少内存。
"""
import json, os, sys, time
from pathlib import Path
R = Path('D:/ntu_related/dissertation/Zero_shot'); P = R / 'deployment/libero_four_conditions_eval_v1'
OUT = R / 'reports/libero_ten_seeds_eval_check_20261220'
sys.path[:0] = [str(P), str(P / 'code'), str(P / 'vendor')]
base = R / 'training_cache/libero_author_8f1084e/libero/libero'
cfg = OUT / '_cfg'; cfg.mkdir(exist_ok=True)
import yaml
(cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'), 'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'), 'datasets': str(cfg)}))
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), MUJOCO_GL='glfw'); sys.path.insert(0, str(base.parents[1]))
import numpy as np, h5py, psutil, torch
from libero.libero.envs import OffScreenRenderEnv
import libero.libero.envs.bddl_utils as B
rows = [r for r in json.load(open(P / 'eval_texts.json', encoding='utf-8'))['tasks'] if r['suite'] == 'libero_goal']
goals = [B.robosuite_parse_problem(str(base / r['bddl']))['goal_state'] for r in rows]
for i, g in enumerate(goals): print(i, g, flush=True)
proc = psutil.Process(); mk = lambda r: OffScreenRenderEnv(bddl_file_name=str(base / r['bddl']), camera_heights=128, camera_widths=128, ignore_done=True, horizon=400, control_freq=20)
m0 = proc.memory_info().rss; e1 = mk(rows[0]); m1 = proc.memory_info().rss; e2 = mk(rows[0]); m2 = proc.memory_info().rss
res = {'rss_mb': {'first_env': (m1 - m0) / 2**20, 'second_env': (m2 - m1) / 2**20}, 'demos': {}}
e1.close(); e2.close()
hold = lambda env: [all(env.env._eval_predicate(s) for s in g) for g in goals]
step_t = []; pred_t = []
for i, r in enumerate(rows):
    env = mk(r); env.reset(); f = h5py.File('F:/LIBERO/libero_goal/' + Path(r['bddl']).stem + '_demo.hdf5', 'r')
    for d in range(3):
        g = f['data/demo_%d' % d]; env.reset(); env.set_init_state(g['states'][0]); first = [None] * 10; start = hold(env); at_own = None
        for t, a in enumerate(g['actions'][()]):
            t0 = time.perf_counter(); env.step(a); t1 = time.perf_counter(); h = hold(env); t2 = time.perf_counter()
            step_t.append(t1 - t0); pred_t.append(t2 - t1)
            for k in range(10):
                if h[k] and first[k] is None: first[k] = t
            if h[i] and at_own is None: at_own = [k for k in range(10) if h[k]]
            if h[i]: break
        res['demos']['%d_%d' % (i, d)] = {'start_true': [k for k in range(10) if start[k]], 'first': first, 'at_own': at_own}
        print(i, d, 'start', [k for k in range(10) if start[k]], 'ever', [k for k in range(10) if first[k] is not None], 'at own success', at_own, flush=True)
    env.close(); f.close()
res['step_ms'] = 1000 * float(np.median(step_t)); res['predicates_ms'] = 1000 * float(np.median(pred_t))
# 模型推理（20 个一批，假画面）
from native_policy import NativeActionPolicy
from frozen_visual_backbone import FrozenDinoVision, dino_config
import evaluate_four_conditions as four
proto = four.read(P / 'protocol.json')
v = FrozenDinoVision(dino_config(Path(proto['local_dino_assets']))).cuda().eval().requires_grad_(False)
from native_data import prepare_pixels
pay = torch.load(R / 'reports/libero_four_conditions_smoke_20261112/chunk_v2/straight/libero_goal_none_s42/policy_final.pt', map_location='cpu', weights_only=False)
m = NativeActionPolicy(pay['model_config']).cuda().eval().requires_grad_(False); m.load_state_dict(pay['state'])
im = np.random.default_rng(0).integers(0, 255, (20, 128, 128, 3), dtype=np.uint8)
for b in (10, 20):
    tt = []
    for _ in range(4):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode():
            vis = v(pixel_values=prepare_pixels(im[:b]).cuda()).last_hidden_state.half().float()
            c = m.context(vis, pay['language'][:1].float().cuda().expand(b, -1, -1), pay['attention_mask'][:1].cuda().expand(b, -1), torch.zeros(b, 9).cuda())
            four.sample_with_noise(m, c, torch.randn(b, 100, 16, 7).cuda())
        torch.cuda.synchronize(); tt.append(time.perf_counter() - t0)
    res['model_call_s_batch%d' % b] = float(np.median(tt[1:]))
res['gpu_gib'] = torch.cuda.max_memory_reserved() / 2**30
json.dump(res, open(OUT / 'predicates_and_speed.json', 'w'), indent=1)
print({k: v for k, v in res.items() if k != 'demos'})
