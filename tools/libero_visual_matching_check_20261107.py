"""检查：测试时把 LIBERO 画面改得像 Bridge（机器人涂黑 / 背景换成 Bridge 平均色），DINO 相似度能提高多少。
规则见 docs/LIBERO_VISUAL_MATCHING_CHECK_20261107.md。场景、相机、相似度算法与 q3_camera_viewpoint.py 相同。

用法（LIBERO 环境）：training_cache/libero_native_env_v1/Scripts/python.exe tools/libero_visual_matching_check_20261107.py [--one]
--one 只渲染第一个场景并存示例图，用来检查分割是否正确。
"""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/libero_visual_matching_20261107'
SIZE = 256
SUITES = ('libero_goal', 'libero_object', 'libero_spatial', 'libero_10')
ROBOT_PREFIX = ('robot0_', 'gripper0_', 'mount0_')
BACKGROUND_WORDS = ('table', 'floor', 'wall')
VARIANTS = ('V0_original', 'V1_robot_black', 'V2_background_bridge_mean', 'V3_both')
sys.path[:0] = [str(ROOT / 'deployment/patch_readout_v2'), str(ROOT / 'code'), str(ROOT / 'diagnostics')]


def bridge_mean_color():
    z = np.load(ROOT / 'deployment/separate_fit_v1/data/bridge/inputs.npz')
    images = z['images'][z['split'] == 0]
    return images.reshape(-1, 3).mean(0).round().astype(np.uint8)


def masks(sim, seg):
    """seg: (H,W,2) objtype/objid，已和 RGB 同样翻转。返回 robot、background 两个布尔图。"""
    import mujoco
    m = sim.model
    geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    ids = np.where(geom, seg[..., 1], -1)
    names = {}
    for g in np.unique(ids[ids >= 0]):
        body = int(m.geom_bodyid[g])
        names[int(g)] = (m.body_id2name(body) or '', body)
    robot = np.zeros(ids.shape, bool); background = ~geom | (ids < 0)
    for g, (name, body) in names.items():
        if name.startswith(ROBOT_PREFIX):
            robot |= ids == g
        elif body == 0 or any(w in name.lower() for w in BACKGROUND_WORDS):
            background |= ids == g
    return robot, background & ~robot, sorted({n for n, _ in names.values()})


def collect(limit=None):
    from offline_direction_check import PACKAGE, LIBERO
    cfg = ROOT / '.tmp_whatif/visual_matching_libero_config'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(PACKAGE),
        'bddl_files': str(PACKAGE / 'bddl_files'), 'init_states': str(PACKAGE / 'init_files'),
        'assets': str(PACKAGE / 'assets'), 'datasets': str(LIBERO)}), encoding='utf-8')
    os.environ.update(MUJOCO_GL='glfw', LIBERO_CONFIG_PATH=str(cfg))
    import robosuite
    from libero.libero.envs import OffScreenRenderEnv
    from run_libero_native_interface_20261020 import relocate_xml
    color = bridge_mean_color(); scenes = []
    for suite in SUITES:
        for t in sorted(p.stem for p in (PACKAGE / 'bddl_files' / suite).glob('*.bddl')):
            with h5py.File(LIBERO / suite / (t + '_demo.hdf5'), 'r') as f:
                initial, xml = f['data/demo_0/states'][0], f['data/demo_0'].attrs['model_file']
            env = OffScreenRenderEnv(bddl_file_name=str(PACKAGE / 'bddl_files' / suite / (t + '.bddl')),
                                     camera_heights=128, camera_widths=128)
            env.seed(20261026); env.reset()
            relocated, _ = relocate_xml(xml, Path(robosuite.__file__).parent, PACKAGE / 'assets')
            env.reset_from_xml_string(relocated); env.sim.reset(); env.set_init_state(initial)
            if np.max(np.abs(env.get_sim_state() - initial)) >= 1e-12:
                raise ValueError('Initial state not restored exactly: ' + t)
            rgb = env.sim.render(camera_name='agentview', width=SIZE, height=SIZE, depth=False).astype(np.uint8)[::-1].copy()
            seg = env.sim.render(camera_name='agentview', width=SIZE, height=SIZE, depth=False, segmentation=True)[::-1]
            robot, background, body_names = masks(env.sim, seg)
            v1 = rgb.copy(); v1[robot] = 0
            v2 = rgb.copy(); v2[background] = color
            v3 = v2.copy(); v3[robot] = 0
            scenes.append({'suite': suite, 'task': t, 'images': dict(zip(VARIANTS, (rgb, v1, v2, v3))),
                           'robot_fraction': float(robot.mean()), 'background_fraction': float(background.mean()), 'bodies': body_names})
            env.close(); print('SCENE', suite, t, 'robot %.3f background %.3f' % (robot.mean(), background.mean()), flush=True)
            if limit and len(scenes) >= limit:
                return scenes, color
    return scenes, color


def sheet(scenes, path):
    from PIL import Image
    rows = [np.concatenate([sc['images'][v] for v in VARIANTS], 1) for sc in scenes]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def main():
    one = '--one' in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / 'result.json'
    if not one and result_path.exists():
        raise FileExistsError(f'{result_path} exists; no overwrite')
    scenes, color = collect(1 if one else None)
    if one:
        sheet(scenes, OUT / 'check_one_scene.png'); print('bodies', scenes[0]['bodies']); return
    sheet([scenes[i] for i in (0, 10, 20, 30)], OUT / 'examples.png')
    import online_policy as op
    from offline_gate2 import CLIP, DINO, MAPPING, MODELS
    cache = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
    vis = np.load(cache / 'visual_views.npy', mmap_mode='r')
    with np.load(cache / 'numeric.npz') as z:
        role = z['role']
    cls = np.asarray(vis[:, 0, 0], np.float32); cls /= np.linalg.norm(cls, axis=1, keepdims=True)
    bank, dev = cls[role == 0], cls[role == 1]
    policy = op.load_policy(MODELS['B3_vision_delta_aug'], clip_dir=CLIP, dino_dir=DINO,
                            mapping=json.loads(MAPPING.read_text(encoding='utf-8')), device='cuda', sampling_seed=1101)
    out = {'rule': 'docs/LIBERO_VISUAL_MATCHING_CHECK_20261107.md', 'size': SIZE, 'scenes': len(scenes),
           'bridge_mean_color_rgb': color.tolist(), 'bridge_dev_to_train_nearest_cls_cosine': float((dev @ bank.T).max(1).mean()),
           'q3_agentview_reference': 0.446, 'robot_fraction_mean': float(np.mean([s['robot_fraction'] for s in scenes])),
           'background_fraction_mean': float(np.mean([s['background_fraction'] for s in scenes])), 'by_variant': {}}
    for v in VARIANTS:
        f = np.array([policy._visual(sc['images'][v])[0, 0].cpu().numpy() for sc in scenes], np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True); nearest = (f @ bank.T).max(1)
        out['by_variant'][v] = {'mean': float(nearest.mean()),
                                'by_suite': {su: float(nearest[[i for i, s in enumerate(scenes) if s['suite'] == su]].mean()) for su in SUITES}}
        print('VARIANT', v, round(float(nearest.mean()), 3), flush=True)
    base = out['by_variant']['V0_original']['mean']
    out['clearly_closer'] = {v: bool(out['by_variant'][v]['mean'] >= base + 0.10) for v in VARIANTS[1:]}
    result_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8'); print('WRITTEN', result_path)


if __name__ == '__main__':
    main()
