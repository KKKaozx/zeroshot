"""待排除清单第2项：画面差距里，LIBERO 渲染分辨率占多少？（本机，不训练、不执行动作）

LIBERO 工程试验和此前所有检查都用 128x128 渲染；Bridge 原图是 256x256。两者进入 DINO 前都被
letterbox 到 224。这里在同一初始状态下用 agentview 相机分别渲染 128/256/512，比较：
  1. 画面相似度：DINO CLS 到最近 Bridge 训练画面的余弦（v2本机缓存原图版本的 CLS），
     参照 = Bridge 开发画面到训练画面的同一指标
  2. 语言方向（B3）：与 offline_direction_check 完全相同的指标，只换渲染分辨率
场景：LIBERO-Goal/Object/Spatial/10 各10个任务 demo_0 初始状态（只读初始状态与XML）；方向检查只用 Goal/Object。
渲染分辨率是仿真器的通用设置，不是用目标域数据训练或调参。
"""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / 'deployment/patch_readout_v2'
sys.path[:0] = [str(V2), str(ROOT / 'code'), str(ROOT / 'diagnostics')]
from offline_gate2 import CLIP, DINO, MAPPING, MODELS  # noqa: E402
from offline_direction_check import PACKAGE, LIBERO, WAYPOINT, bddl_first_target, analyse  # noqa: E402

CACHE = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
OUT = ROOT / 'reports/open_questions_20261102/q2_render_resolution.json'
SIZES = (128, 256, 512)
SUITES = ('libero_goal', 'libero_object', 'libero_spatial', 'libero_10')
DIRECTION_SUITES = ('libero_goal', 'libero_object')


def collect():
    cfg = ROOT / '.tmp_whatif/q2_libero_config'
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
            rgb = {s: camera_rgb_for_policy(env.sim.render(camera_name='agentview', width=s, height=s, depth=False)
                                            .astype(np.uint8), 'opengl') for s in SIZES}
            # 128 渲染必须与试验时的观测完全一致，否则比较的不是同一画面
            if not np.array_equal(rgb[128], camera_rgb_for_policy(obs['agentview_image'], 'opengl')):
                raise ValueError('Direct 128 render differs from the observation image: ' + t)
            m, d = env.sim.model, env.sim.data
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
    import online_policy as op
    from PIL import Image
    scenes = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for s in SIZES:     # 留一张示例图供人工查看
        Image.fromarray(scenes[0]['rgb'][s]).save(OUT.parent / f'q2_example_{s}.png')

    vis = np.load(CACHE / 'visual_views.npy', mmap_mode='r')
    with np.load(CACHE / 'numeric.npz') as z:
        role = z['role']
    cls = np.asarray(vis[:, 0, 0], np.float32)
    cls /= np.linalg.norm(cls, axis=1, keepdims=True)
    bank, dev = cls[role == 0], cls[role == 1]
    out = {'sizes': SIZES, 'suites': SUITES, 'scenes': len(scenes),
           'bridge_dev_to_train_nearest_cls_cosine': float((dev @ bank.T).max(1).mean()), 'by_size': {}}

    policy = op.load_policy(MODELS['B3_vision_delta_aug'], clip_dir=CLIP, dino_dir=DINO,
                            mapping=json.loads(MAPPING.read_text(encoding='utf-8')), device='cuda', sampling_seed=1101)
    for s in SIZES:
        feats = np.array([policy._visual(sc['rgb'][s])[0, 0].cpu().numpy() for sc in scenes], np.float32)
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
                    wp = policy({'rgb_upright': sc['rgb'][s], 'instruction': o['instruction'],
                                 'reference_position_m': sc['eef_p'], 'reference_quaternion_xyzw': sc['eef_q'],
                                 'current_open_command': None})
                    e.append(sc['eef_p'] + wp[WAYPOINT, :3] * 0.1)
                t = np.array([o['target_p'] if o['target_p'] is not None else [np.nan] * 3 for o in sc['options']])
                records.append((np.array(e), t, sc['eef_p']))
            res['direction_B3'][su] = analyse(records)
        out['by_size'][str(s)] = res
        print('SIZE', s, json.dumps({'nearest': round(res['libero_to_bridge_train_nearest_cls_cosine'], 3),
              'by_suite': {k: round(v, 3) for k, v in res['by_suite'].items()},
              'direction': {su: {k: round(r[k], 4) for k in ('contrast_mean_m', 'cosine_mean_assumed_axes',
                                                              'exploratory_label_permutation_p')}
                            for su, r in res['direction_B3'].items()}}), flush=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('BRIDGE_REF', round(out['bridge_dev_to_train_nearest_cls_cosine'], 3))
    print('Q2_WRITTEN', OUT)


if __name__ == '__main__':
    main()
