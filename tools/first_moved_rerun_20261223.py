"""重跑 300 个"动了不止一个物体、什么任务都没做成"的失败回合，补记各物体第一次被移动的步数（预测文件第 4 节的规则）。模型和设置同正式评测；可续跑。"""
import json, os, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'deployment/vla_adapter_para_v1')); import evaluate_para as ev
OUT = R/'reports/default_explanation_20261223/first_moved'; LOG = OUT/'episodes.jsonl'; sys.argv = sys.argv[:1]
OUT.mkdir(parents=True, exist_ok=True); MOVE = ev.MOVABLE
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
    first = {g: 0 for g in goals if holds(g)}; fix = lambda: np.concatenate([np.atleast_1d(inner.sim.data.get_joint_qpos(j)) for f in ('wooden_cabinet_1', 'flat_stove_1') for j in inner.get_object(f).joints]); fix0 = fix(); when = {}; pos0 = {k: inner.sim.data.body_xpos[inner.obj_body_id[k]].copy() for k in ev.MOVABLE}; moved = dict.fromkeys(ev.MOVABLE, 0.); queue = []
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
        for k in moved:
            moved[k] = max(moved[k], float(np.linalg.norm(inner.sim.data.body_xpos[inner.obj_body_id[k]]-pos0[k])))
            if moved[k] > .03: when.setdefault(k, tick)
        for j, v in enumerate(np.abs(fix()-fix0)):
            if v > (.02 if j < 3 else .1): when.setdefault('cabinet' if j < 3 else 'stove', tick)
    return {str(g): v for g, v in sorted(first.items())}, {k: round(v, 4) for k, v in moved.items()}, when
import collections, random
ps = np.load(R/'reports/para_prediction_20261222/per_sentence.npz'); pool = []
for t in (0, 2, 7, 8, 9):
    for st in range(5):
        for l in open(R/('reports/formal_vla_para_20261220/state%d_task%d.jsonl' % (st, t)), encoding='utf-8'):
            q = json.loads(l); f = q['fixture_moved']
            if q['key'].startswith('original') or q['success'] or any(v > 0 for g, v in q['goal_first_tick'].items() if int(g) != t): continue
            if sum(v > .03 for v in q['moved_m'].values())+any(abs(v) > .02 for v in f['wooden_cabinet_1'])+(abs(f['flat_stove_1'][0]) > .1) > 1: pool.append(q)
print('episodes with several objects moved', len(pool)); pick = random.Random(0).sample(sorted(pool, key=lambda q: q['key']), 300); by = collections.defaultdict(list)
for q in pick: by[q['task_id']].append(q)
ev.keep_awake(True); t0 = time.time(); n = 0
try:
    for t, qs in sorted(by.items()):
        r_ = tasks[t]; I = np.asarray(torch.load(base/r_['init_states'], weights_only=False)); env = OffScreenRenderEnv(bddl_file_name=str(base/r_['bddl']), camera_heights=256, camera_widths=256, ignore_done=True, horizon=360)
        for q in qs:
            if q['key'] in done: continue
            f, mv, when = episode(env, I[q['state']], q['text'])
            with LOG.open('a', encoding='utf-8') as h: h.write(json.dumps({'key': q['key'], 'scene': t, 'state': q['state'], 'when': when, 'same_as_saved': max(abs(mv[k]-q['moved_m'][k]) for k in mv) < 1e-3, 'goal_first_tick': f})+'\n')
            n += 1
        env.close(); print('scene', t, 'done', n, '%.0f s' % (time.time()-t0), flush=True)
    print('ALL_DONE', flush=True)
finally: ev.keep_awake(False)
