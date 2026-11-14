"""离线检查：在LIBERO里换指令后，预测路径是不是朝"指令点名的物体"去？（不执行动作、不训练）

场景：LIBERO-Goal 与 LIBERO-Object 各10个任务的 demo_0 初始状态（只读初始状态和XML，不读动作/后续观测）。
同一画面、同一末端位姿、同一采样种子，依次给同套件全部10条指令，各得一条16步预测路径
（与仿真相同的 policy(request) 接口和未校准映射，转成世界坐标）。
每条指令的"目标" = BDDL obj_of_interest 的第一个对象（要先去碰的东西）；画面里没有该对象就跳过。

主指标（预先写定，看结果前固定）：
  contrast  对指令j的目标t：其他指令终点到t的平均距离 − 指令j终点到t的距离（>0 表示按点名方向偏）
  cosine    指令j终点相对"本画面全部指令终点均值"的偏移，与t相对"全部目标均值"的偏移之间的余弦
探索性（不作判据）：对偏移做48种坐标轴置换/翻转取最好的余弦，并与打乱目标后的同样最好值比较，
  用来判断"方向不对"是否可能只是坐标轴没校准。
v2（direction_check_v2.json）：主指标不变；探索性零分布改为"整套指令标签统一置换"
  （同一置换用于所有画面，保留同一指令在各画面重复出现的结构；v1逐对打乱偏宽松），
  并记录最好的置换矩阵和原始终点/目标(.npz)。
"""
import itertools
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'code'), str(ROOT / 'diagnostics')]
from offline_gate2 import CLIP, DINO, MAPPING, MODELS  # noqa: E402

PACKAGE = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
LIBERO = ROOT.parent / 'dataset/LIBERO'
OUT = ROOT / 'reports/patch_readout_v2_241155/direction_check_v2.json'
RAW = OUT.with_suffix('.npz')
SUITES = ('libero_goal', 'libero_object')
WAYPOINT = 15          # 第16个航点 = 3.2秒后
MIN_SPREAD = 0.01


def bddl_first_target(path):
    text = ' '.join(path.read_text(encoding='utf-8').split())
    i = text.index('(:obj_of_interest')
    return text[i:text.index(')', i)].split()[1]


def collect_scenes():
    """每个任务：初始画面、末端位姿、本套件所有目标对象在该场景中的位置。"""
    cfg = ROOT / '.tmp_whatif/direction_libero_config'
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
            scenes.append({'suite': suite, 'task': t, 'rgb': camera_rgb_for_policy(obs['agentview_image'], 'opengl'),
                           'eef_p': p, 'eef_q': q,
                           'options': [{'task': k, 'instruction': instructions[k], 'target': targets[k],
                                        'target_p': where(targets[k])} for k in tasks]})
            env.close()
            print('SCENE', suite, t, sum(o['target_p'] is not None for o in scenes[-1]['options']), flush=True)
    return scenes


def endpoints(policy, scene):
    out = []
    for o in scene['options']:
        policy.reset()                       # 每条指令同一种子(1101)、无历史
        wp = policy({'rgb_upright': scene['rgb'], 'instruction': o['instruction'],
                     'reference_position_m': scene['eef_p'], 'reference_quaternion_xyzw': scene['eef_q'],
                     'current_open_command': None})
        out.append(scene['eef_p'] + wp[WAYPOINT, :3] * 0.1)        # target_position_scale = 0.1
    return np.array(out)


def signed_permutations():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            yield m


def analyse(records):
    """records: 每个场景 (终点[J,3], 目标[J,3]或nan, 末端位置)。"""
    contrast, A, offsets = [], [], []
    for e, t, _ in records:
        idx = np.flatnonzero(~np.isnan(t[:, 0]))
        if len(idx) < 2:
            continue
        for j in idx:
            others = [k for k in idx if k != j]
            contrast.append(np.linalg.norm(e[others] - t[j], axis=1).mean() - np.linalg.norm(e[j] - t[j]))
        de = np.full_like(e, np.nan)
        dt = np.full_like(t, np.nan)
        de[idx] = e[idx] - e[idx].mean(0)
        dt[idx] = t[idx] - t[idx].mean(0)
        A.append(de)
        offsets.append(dt)
    contrast = np.array(contrast)
    A, T = np.array(A), np.array(offsets)          # [画面, 指令, 3]

    def mean_cos(M, targets):
        a, b = A.reshape(-1, 3) @ M.T, targets.reshape(-1, 3)
        ok = (~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0]) & (np.linalg.norm(np.nan_to_num(b), axis=1) >= MIN_SPREAD)
              & (np.linalg.norm(np.nan_to_num(a), axis=1) > 0))
        a, b = a[ok], b[ok]
        return float(np.mean(np.sum(a * b, axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))), int(ok.sum())

    rng = np.random.default_rng(20261102)
    boot = [contrast[rng.integers(0, len(contrast), len(contrast))].mean() for _ in range(2000)]
    mats = list(signed_permutations())
    scores = [mean_cos(M, T)[0] for M in mats]
    best = int(np.argmax(scores))
    # 零分布：同一个指令标签置换作用于所有画面（保留同一指令在各画面重复出现的结构）
    null = [max(mean_cos(M, T[:, rng.permutation(T.shape[1])])[0] for M in mats) for _ in range(200)]
    return {'pairs': int(len(contrast)), 'contrast_mean_m': float(contrast.mean()),
            'contrast_ci95_m': np.percentile(boot, [2.5, 97.5]).tolist(),
            'contrast_fraction_positive': float((contrast > 0).mean()),
            'cosine_pairs': mean_cos(np.eye(3), T)[1], 'cosine_mean_assumed_axes': mean_cos(np.eye(3), T)[0],
            'exploratory_best_axis_cosine': scores[best], 'exploratory_best_axis_matrix': mats[best].tolist(),
            'exploratory_label_permutation_best_cosine_p95': float(np.percentile(null, 95)),
            'exploratory_label_permutation_p': float((np.array(null) >= scores[best]).mean()),
            'mean_endpoint_offset_from_instruction_mean_m': float(np.nanmean(np.linalg.norm(A, axis=2)))}


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    import torch
    import online_policy as op
    scenes = collect_scenes()
    mapping = json.loads(MAPPING.read_text(encoding='utf-8'))
    out = {'waypoint_index': WAYPOINT, 'suites': SUITES, 'models': {}}
    raw = {}
    for name, ckpt in MODELS.items():
        policy = op.load_policy(ckpt, clip_dir=CLIP, dino_dir=DINO, mapping=mapping, device='cuda', sampling_seed=1101)
        res = {}
        per_suite = {s: [] for s in SUITES}
        for sc in scenes:
            e = endpoints(policy, sc)
            t = np.array([o['target_p'] if o['target_p'] is not None else [np.nan] * 3 for o in sc['options']])
            per_suite[sc['suite']].append((e, t, sc['eef_p']))
        for s in SUITES:
            raw[f'{name}__{s}__endpoints'] = np.array([r[0] for r in per_suite[s]])
            raw[f'{name}__{s}__targets'] = np.array([r[1] for r in per_suite[s]])
            raw[f'{name}__{s}__eef'] = np.array([r[2] for r in per_suite[s]])
            res[s] = analyse(per_suite[s])
            print('DIRECTION', name, s, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                    for k, v in res[s].items()}), flush=True)
        out['models'][name] = res
        del policy
        torch.cuda.empty_cache()
    np.savez(RAW, **raw)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('DIRECTION_WRITTEN', OUT)


if __name__ == '__main__':
    main()
