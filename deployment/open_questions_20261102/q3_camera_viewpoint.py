"""待排除清单第3项：画面差距里，相机视角占多少？（本机，不训练、不执行动作）

LIBERO 自带的第三人称相机都从机器人对面/侧面/正上方看；Bridge 主相机在机械臂身后侧上方
（over-the-shoulder）。这里对同一初始状态渲染（256x256）：
  LIBERO 自带 6 个相机 + 4 个事先按几何写定的"肩后"视角（相对机器人底座和物体中心放置）
比较与第2项相同的两项：
  1. DINO CLS 到最近 Bridge 训练画面的余弦（参照：Bridge 开发→训练 0.845）
  2. B3 语言方向（LIBERO-Goal/Object；动作坐标系与相机无关，仍是机器人底座系）
场景同第2项：Goal/Object/Spatial/10 各10个任务 demo_0 初始状态。
相机位姿是仿真渲染设置，不用 LIBERO 动作或标签；肩后视角不按相似度挑选，属于探索性对照。
"""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

# Bridge 主相机在机械臂身后侧上方往前下方看桌面（over-the-shoulder）。相机位姿按这个几何描述事先写定，
# 相对每个场景的机器人底座和物体中心来放，不根据与 Bridge 的相似度挑选。
# (向后, 向侧面[+为机器人左手], 向上) 米；看向物体中心。
SHOULDER = {
    'shoulder_left_high': (0.30, 0.50, 0.95),
    'shoulder_left_low': (0.30, 0.50, 0.65),
    'shoulder_right_high': (0.30, -0.50, 0.95),
    'behind_high': (0.45, 0.0, 1.10),
}


def lookat_quat(pos, target):
    """MuJoCo相机沿自身-z看、+y朝上；返回 (w,x,y,z)。"""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z], axis=1)
    w = np.sqrt(max(1e-12, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    return np.array([w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)])


def shoulder_pose(base, center, offset):
    """base: 机器人底座; center: 物体中心; offset: (向后, 向左, 向上)。"""
    base, center = np.asarray(base, float), np.asarray(center, float)
    forward = center[:2] - base[:2]
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0]])
    back, side, up = offset
    xy = base[:2] - back * forward + side * left
    return np.array([xy[0], xy[1], base[2] + up]), center


def set_lookat(sim, camera, pos, target):
    i = sim.model.camera_name2id(camera)
    sim.model.cam_pos[i] = pos
    sim.model.cam_quat[i] = lookat_quat(pos, target)
    sim.forward()


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'reports/open_questions_20261102/q3_camera_viewpoint.json'
SIZE = 256
# canonical_agentview 并非每个场景都有（只是 agentview 平移），不纳入，保证所有场景相机集合一致
BUILTIN = ('agentview', 'frontview', 'birdview', 'sideview', 'robot0_robotview', 'robot0_eye_in_hand')
SCRATCH_CAMERA = 'sideview'          # 自带相机全部渲染完后，借用它摆放肩后视角
SUITES = ('libero_goal', 'libero_object', 'libero_spatial', 'libero_10')
DIRECTION_SUITES = ('libero_goal', 'libero_object')
sys.path[:0] = [str(ROOT / 'deployment/patch_readout_v2'), str(ROOT / 'code'), str(ROOT / 'diagnostics')]


def collect():
    from offline_direction_check import PACKAGE, LIBERO, bddl_first_target
    cfg = ROOT / '.tmp_whatif/q3_libero_config'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(PACKAGE),
        'bddl_files': str(PACKAGE / 'bddl_files'), 'init_states': str(PACKAGE / 'init_files'),
        'assets': str(PACKAGE / 'assets'), 'datasets': str(LIBERO)}), encoding='utf-8')
    os.environ.update(MUJOCO_GL='glfw', LIBERO_CONFIG_PATH=str(cfg))
    import robosuite
    from libero.libero.envs import OffScreenRenderEnv
    from run_libero_native_interface_20261020 import relocate_xml
    from libero_waypoint_execution import _pose
    from libero_action_interface import camera_rgb_for_policy
    scenes = []
    for suite in SUITES:
        tasks = sorted(p.stem for p in (PACKAGE / 'bddl_files' / suite).glob('*.bddl'))
        targets = {t: bddl_first_target(PACKAGE / 'bddl_files' / suite / (t + '.bddl')) for t in tasks}
        instructions = {}
        for t in tasks:
            with h5py.File(LIBERO / suite / (t + '_demo.hdf5'), 'r') as f:
                instructions[t] = json.loads(f['data'].attrs['problem_info'])['language_instruction']
        for t in tasks:
            with h5py.File(LIBERO / suite / (t + '_demo.hdf5'), 'r') as f:
                initial, xml = f['data/demo_0/states'][0], f['data/demo_0'].attrs['model_file']
            env = OffScreenRenderEnv(bddl_file_name=str(PACKAGE / 'bddl_files' / suite / (t + '.bddl')),
                                     camera_heights=128, camera_widths=128)
            env.seed(20261026)
            env.reset()
            relocated, _ = relocate_xml(xml, Path(robosuite.__file__).parent, PACKAGE / 'assets')
            env.reset_from_xml_string(relocated)
            env.sim.reset()
            obs = env.set_init_state(initial)
            if np.max(np.abs(env.get_sim_state() - initial)) >= 1e-12:
                raise ValueError('Initial state not restored exactly: ' + t)

            def render(cam):
                raw = env.sim.render(camera_name=cam, width=SIZE, height=SIZE, depth=False)
                return camera_rgb_for_policy(raw.astype(np.uint8), 'opengl')

            rgb = {cam: render(cam) for cam in BUILTIN}
            m, d = env.sim.model, env.sim.data
            base = d.body_xpos[m.body_name2id('robot0_base')].copy()
            center = np.mean([v for k, v in obs.items()
                              if k.endswith('_pos') and not k.startswith('robot0') and '_to_' not in k], axis=0)
            for name, offset in SHOULDER.items():
                set_lookat(env.sim, SCRATCH_CAMERA, *shoulder_pose(base, center, offset))
                rgb[name] = render(SCRATCH_CAMERA)
            sites = {m.site_id2name(i) for i in range(m.nsite)}
            fixtures = getattr(env.env, 'fixtures_dict', {})

            def where(name):
                if name + '_pos' in obs:
                    return np.asarray(obs[name + '_pos'], float)
                if name in sites:
                    return d.site_xpos[m.site_name2id(name)].copy()
                if name in fixtures:
                    return d.body_xpos[m.body_name2id(fixtures[name].root_body)].copy()
                return None

            p, q = _pose(obs)
            scenes.append({'suite': suite, 'task': t, 'rgb': rgb, 'eef_p': p, 'eef_q': q,
                           'options': [{'instruction': instructions[k], 'target_p': where(targets[k])} for k in tasks]})
            env.close()
            print('SCENE', suite, t, flush=True)
    return scenes


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    scenes = collect()
    import torch
    from PIL import Image
    import online_policy as op
    from offline_gate2 import CLIP, DINO, MAPPING, MODELS
    from offline_direction_check import WAYPOINT, analyse
    cams = list(BUILTIN) + list(SHOULDER)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for i in (0, 10):        # Goal 与 Object 各一张全部视角拼图，供人工查看
        name = 'q3_views_' + scenes[i]['suite'] + '.png'
        Image.fromarray(np.concatenate([scenes[i]['rgb'][c] for c in cams], axis=1)).save(OUT.parent / name)

    cache = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
    vis = np.load(cache / 'visual_views.npy', mmap_mode='r')
    with np.load(cache / 'numeric.npz') as z:
        role = z['role']
    cls = np.asarray(vis[:, 0, 0], np.float32)
    cls /= np.linalg.norm(cls, axis=1, keepdims=True)
    bank, dev = cls[role == 0], cls[role == 1]
    out = {'size': SIZE, 'cameras': cams, 'shoulder_offsets_back_left_up_m': SHOULDER, 'scenes': len(scenes),
           'bridge_dev_to_train_nearest_cls_cosine': float((dev @ bank.T).max(1).mean()), 'by_camera': {}}
    policy = op.load_policy(MODELS['B3_vision_delta_aug'], clip_dir=CLIP, dino_dir=DINO,
                            mapping=json.loads(MAPPING.read_text(encoding='utf-8')), device='cuda', sampling_seed=1101)
    for cam in cams:
        feats = np.array([policy._visual(sc['rgb'][cam])[0, 0].cpu().numpy() for sc in scenes], np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)
        nearest = (feats @ bank.T).max(1)
        res = {'libero_to_bridge_train_nearest_cls_cosine': float(nearest.mean()),
               'by_suite': {su: float(nearest[[i for i, sc in enumerate(scenes) if sc['suite'] == su]].mean())
                            for su in SUITES}, 'direction_B3': {}}
        for su in DIRECTION_SUITES:
            records = []
            for sc in [x for x in scenes if x['suite'] == su]:
                e = []
                for o in sc['options']:
                    policy.reset()
                    wp = policy({'rgb_upright': sc['rgb'][cam], 'instruction': o['instruction'],
                                 'reference_position_m': sc['eef_p'], 'reference_quaternion_xyzw': sc['eef_q'],
                                 'current_open_command': None})
                    e.append(sc['eef_p'] + wp[WAYPOINT, :3] * 0.1)
                t = np.array([o['target_p'] if o['target_p'] is not None else [np.nan] * 3 for o in sc['options']])
                records.append((np.array(e), t, sc['eef_p']))
            res['direction_B3'][su] = analyse(records)
        out['by_camera'][cam] = res
        summary = {su: {k: round(r[k], 4) for k in ('contrast_mean_m', 'cosine_mean_assumed_axes',
                                                     'exploratory_label_permutation_p')}
                   for su, r in res['direction_B3'].items()}
        print('CAMERA', cam, json.dumps({'nearest': round(res['libero_to_bridge_train_nearest_cls_cosine'], 3),
                                         'direction': summary}), flush=True)
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('BRIDGE_REF', round(out['bridge_dev_to_train_nearest_cls_cosine'], 3))
    print('Q3_WRITTEN', OUT)


if __name__ == '__main__':
    main()
