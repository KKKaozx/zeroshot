"""VLA-Adapter with an empty, neutral or nonsense instruction. Plan and prediction: docs/DEFAULT_TASK_TEST_20261222_zh.md
Same model, input, environment and seeds as deployment/vla_adapter_para_v1/evaluate_para.py; episodes always run 300 steps. Resumable."""
import json, os, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'deployment/vla_adapter_para_v1')); import evaluate_para as ev
OUT = R/'reports/default_task_20261222'; LOG = OUT/'episodes.jsonl'; smoke = '--check' in sys.argv; sys.argv = sys.argv[:1]
TEXTS = {'empty': '', 'neutral': 'do something', 'nonsense': 'xxx'}
os.environ.update(LIBERO_CONFIG_PATH=str(R/'reports/formal_vla_para_20261220/_libero_config'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='3', WANDB_MODE='disabled'); os.environ.setdefault('MUJOCO_GL', 'glfw')
vla, lib = R/'training_cache/vla_adapter_src', R/'training_cache/libero_author_8f1084e'; ck = R/'training_cache/vla_adapter_ckpt/LIBERO-Goal-Pro'; base = lib/'libero/libero'
done = ev.load_done(LOG); os.chdir(vla); sys.argv.append('libero'); sys.path[:0] = [str(vla), str(lib)]
import tensorflow as tf; tf.config.set_visible_devices([], 'GPU')
import numpy as np, torch
import libero.libero.envs.bddl_utils as BDDLUtils
from libero.libero.envs import OffScreenRenderEnv
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, resize_image_for_policy
from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model, invert_gripper_action, normalize_gripper_action, set_seed_everywhere
class Cfg:
    model_family = 'openvla'; pretrained_checkpoint = str(ck); use_l1_regression = True; use_minivlm = True; num_diffusion_steps = 50; use_film = False
    num_images_in_input = 2; use_proprio = True; center_crop = True; num_open_loop_steps = 8; unnorm_key = 'libero_goal'; load_in_8bit = False
    load_in_4bit = False; task_suite_name = 'libero_goal'; save_version = 'vla-adapter'; use_pro_version = True
cfg = Cfg(); set_seed_everywhere(7); m = get_model(cfg); m.set_version('vla-adapter')
if cfg.unnorm_key not in m.norm_stats: cfg.unnorm_key = 'libero_goal_no_noops'
prop = get_proprio_projector(cfg, m.llm_dim, proprio_dim=8); head = get_action_head(cfg, m.llm_dim); proc = get_processor(cfg); size = get_image_resize_size(cfg)
rec = ev.Recorder(m, head, proc, OUT); (OUT/'repr').mkdir(exist_ok=True)
tasks = {r['task_id']: r for r in ev.read(R/'deployment/vla_adapter_eval_v1/eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'}
goals = {t: BDDLUtils.robosuite_parse_problem(str(base/r['bddl']))['goal_state'] for t, r in tasks.items()}
orig = [r['text'] for r in ev.read(ev.HERE/'para_texts.json')['originals']]
def episode(env, init, text, save=None):
    inner = env.env; holds = lambda g: all(inner._eval_predicate(x) for x in goals[g]); env.seed(0); env.reset(); obs = env.set_init_state(init)
    for _ in range(10): obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    first = {g: 0 for g in goals if holds(g)}; pos0 = {k: inner.sim.data.body_xpos[inner.obj_body_id[k]].copy() for k in ev.MOVABLE}; moved = dict.fromkeys(ev.MOVABLE, 0.); queue = []
    for tick in range(1, 301):
        if not queue:
            ob = {'full_image': resize_image_for_policy(get_libero_image(obs), size), 'wrist_image': resize_image_for_policy(get_libero_wrist_image(obs), size),
                  'state': np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']))}
            rec.on = tick == 1
            queue = list(get_action(cfg, m, ob, text, processor=proc, action_head=head, proprio_projector=prop, noisy_action_projector=None, use_film=False, use_minivlm=True))
            if rec.on:
                D = rec.got['head_in'][0, :, rec.image_tokens:].float().cpu().numpy().astype(np.float16); E = rec.got['chunk'].float().cpu().numpy().reshape(8, 7); rec.got = {}; rec.on = False
                if save: np.savez(save, D=D, E=E)
        a = invert_gripper_action(normalize_gripper_action(np.asarray(queue.pop(0)), binarize=True)); obs, _, _, _ = env.step(a.tolist())
        for g in goals:
            if g not in first and holds(g): first[g] = tick
        for k in moved: moved[k] = max(moved[k], float(np.linalg.norm(inner.sim.data.body_xpos[inner.obj_body_id[k]]-pos0[k])))
    return {str(g): v for g, v in sorted(first.items())}, {k: round(v, 4) for k, v in moved.items()}, E
ev.keep_awake(True); t0 = time.time(); n = 0
try:
    for t in ([0, 3, 9] if smoke else range(10)):
        r = tasks[t]; I = np.asarray(torch.load(base/r['init_states'], weights_only=False)); env = OffScreenRenderEnv(bddl_file_name=str(base/r['bddl']), camera_heights=256, camera_widths=256, ignore_done=True, horizon=360)
        if smoke:      # the original instruction must reproduce the formal run: first action chunk and completion step
            f, mv, E = episode(env, I[1], orig[t]); old = [json.loads(l) for l in open(R/('reports/formal_vla_para_20261220/state1_task%d.jsonl' % t), encoding='utf-8')]; old = next(x for x in old if x['key'] == 'original_eval%d:1' % t)
            print('CHECK task', t, 'now', f, '| formal run', old['goal_first_tick'], '| first chunk identical', np.array_equal(E, np.load(R/'reports/formal_vla_para_20261220'/old['repr'])['E']), flush=True); env.close(); continue
        for s in range(5):
            for name, text in TEXTS.items():
                key = '%s:%d:%d' % (name, t, s)
                if key in done: continue
                f, mv, _ = episode(env, I[s], text, OUT/('repr/%s_%d_%d.npz' % (name, t, s)))
                with LOG.open('a', encoding='utf-8') as h: h.write(json.dumps({'key': key, 'instruction': name, 'scene': t, 'state': s, 'goal_first_tick': f, 'moved_m': mv})+'\n')
                n += 1
        env.close(); print('scene', t, 'done', n, '%.0f s' % (time.time()-t0), flush=True)
    print('ALL_DONE', flush=True)
finally: ev.keep_awake(False)
