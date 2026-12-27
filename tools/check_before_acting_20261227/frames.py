"""First images (after the 10 waiting steps) in the simulator. No policy, no outcome.
python frames.py test         the 105 first images of parts C, U, X of MiniVLA (31 tasks x states 0-2, first task of a scene also 3 and 4)
python frames.py goal|mini    the first image of every demonstration of LIBERO-Goal (256 x 256, VLA-Adapter) or of the 34 trained tasks (224 x 224, MiniVLA)
A demonstration is started as in the official script that rebuilds the training data: its first state, then 10 steps without movement. The furniture is put where it stood in the demonstration."""
import argparse, os, sys, time, xml.etree.ElementTree as ET
from pathlib import Path
import data as d
ap = argparse.ArgumentParser(); ap.add_argument('part', choices=['test', 'goal', 'mini']); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--demos', default='F:/LIBERO'); a = ap.parse_args(); R = d.R; lib = R/'training_cache/libero_author_8f1084e'; base = lib/'libero/libero'; out = d.O/'frames'; out.mkdir(parents=True, exist_ok=True); cfg = d.O/'_libero_config'; cfg.mkdir(exist_ok=True)
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8')
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), TMP=str(R/'training_cache/tmp'), TEMP=str(R/'training_cache/tmp')); os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl'); sys.path.insert(0, str(lib))
import h5py, numpy as np, torch
from libero.libero.envs import OffScreenRenderEnv
tasks, _, Q = d.mini(); goal_files = [t.lower().replace(' ', '_') for t in d.vla()[1]]; suite = 'libero_goal' if a.part == 'goal' else 'libero_90'; size = 256 if a.part == 'goal' else 224
L = sorted({(q['env'], s) for q in Q for s in q['states']}) if a.part == 'test' else [(e, None) for e in range(10 if a.part == 'goal' else 34)]; envs = sorted({e for e, _ in L})[:a.limit or None]; t0 = time.time()
def furniture(env): m = env.env; return {o.root_body: m.sim.model.body_name2id(o.root_body) for o in m.fixtures_dict.values()}
for e in envs:
    f = out/('%s_%02d.npz' % (a.part, e))
    if f.exists(): continue
    name = goal_files[e] if a.part == 'goal' else tasks[e]['name']; env = OffScreenRenderEnv(bddl_file_name=str(base/'bddl_files'/suite/(name+'.bddl')), camera_heights=size, camera_widths=size, ignore_done=True, horizon=200); env.seed(0); env.reset(); M = env.env.sim.model; B = furniture(env); here = {b: (M.body_pos[i].copy(), M.body_quat[i].copy()) for b, i in B.items()}; J = []
    if a.part == 'test': I = np.asarray(torch.load(base/'init_files'/suite/(name+'.pruned_init'), weights_only=False)); J = [(s, I[s], here) for x, s in L if x == e]
    else:
        with h5py.File(Path(a.demos)/suite/(name+'_demo.hdf5'), 'r') as h:
            for k in sorted(h['data'], key=lambda x: int(x.split('_')[1])):
                bodies = {b.get('name'): b for b in ET.fromstring(h['data'][k].attrs['model_file']).iter('body')}; num = lambda b, q, z: np.array(list(map(float, (bodies[b].get(q) or z).split())))
                assert set(B) <= set(bodies), set(B)-set(bodies); J.append((int(k.split('_')[1]), h['data'][k]['states'][0], {b: (num(b, 'pos', '0 0 0'), num(b, 'quat', '1 0 0 0')) for b in B}))
    r = []
    for n, state, place in J:
        env.seed(0); env.reset(); M = env.env.sim.model
        for b, i in furniture(env).items(): M.body_pos[i], M.body_quat[i] = place[b]
        obs = env.set_init_state(state)
        for _ in range(10): obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        r.append((n, obs['agentview_image'].copy(), obs['robot0_eye_in_hand_image'].copy(), np.concatenate((obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos']))))
    env.close(); tmp = f.with_name('tmp_'+f.name); np.savez_compressed(tmp, number=[x[0] for x in r], agent=np.stack([x[1] for x in r]), wrist=np.stack([x[2] for x in r]), state=np.stack([x[3] for x in r])); os.replace(tmp, f); print('%s %s %d images, %.0f s' % (a.part, name, len(r), time.time()-t0), flush=True)
print('FRAMES_DONE', a.part, flush=True)
