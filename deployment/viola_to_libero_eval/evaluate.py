"""VIOLA→LIBERO vs Bridge(B3)→LIBERO 零样本对照（计划 docs/VIOLA_TO_LIBERO_PLAN_20261103.md）。

两个模型跑完全相同的 4 个 LIBERO-90 任务 × 5 个初始状态（demo 0–4 的 states[0]，只读初始状态和 XML），
每回合 100 次策略调用 / 400 tick，记录同样的指标。不训练、不调参、不按结果挑模型；任务不在正式 40 个里。

  viola：作业 243465 的原生策略。每次调用预测 16 步，执行 4 步。指令用它训练时的 sort 句子
         （VIOLA 没有语言，LIBERO 的句子它从没见过；这一点写进结论）。
  b3   ：作业 241155 的 B3，沿用第3关的执行方式（每次调用执行 1 个 5Hz 航点 = 4 tick），指令用 LIBERO 原句。

每次调用结束（每 4 tick）记录：末端位置、所有物体位置、是否成功。指标（事先写定）：
  success          任一调用结束时 LIBERO 自带判定为成功
  target_lifted    点名物体比初始高 ≥ 5 cm（任一记录时刻）
  any_lifted       任何物体比初始高 ≥ 5 cm
  min_dist_target  末端到点名物体的最近距离（m），附初始距离
  net_drift        末端最终位置减初始位置的长度（m）和最大单轴分量

默认只检查就绪；--run 才启动；输出目录已存在就拒绝（不覆盖、不重试）。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = ['LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket',
         'LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket',
         'LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray',
         'LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray']
DEMOS = range(5)
CALLS, TICKS, LIFT_M, WALL_SECONDS = 100, 400, 0.05, 3600
PACKAGE = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
LIBERO90 = ROOT.parent / 'dataset/LIBERO/libero_90'
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
B3 = ROOT / 'reports/patch_readout_v2_241155/B3_policy/policy.pt'
VIOLA_PACKAGE = ROOT / 'deployment/viola_native_v1'
MAPPING = ROOT / 'configs/libero_bridge_pose_mapping_uncalibrated_engineering_20261030.json'
EXECUTION = ROOT / 'configs/libero_nominal_execution_candidate_20261025.json'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def target_object(task):
    text = ' '.join((PACKAGE / 'bddl_files/libero_90' / (task + '.bddl')).read_text(encoding='utf-8').split())
    i = text.index('(:obj_of_interest')
    return text[i:text.index(')', i)].split()[1]


def episode_metrics(records, target):
    import numpy as np
    eef = np.array([r['eef'] for r in records])
    # LIBERO 还给 "<物体>_to_robot0_eef_pos"（相对末端的位置），那不是物体，排除
    names = [n for n in records[0]['objects'] if '_to_' not in n]
    z = np.array([[r['objects'][n][2] for n in names] for r in records])
    rise = z - z[0]
    tgt = np.array([r['objects'][target] for r in records])
    dist = np.linalg.norm(eef - tgt, axis=1)
    net = eef[-1] - eef[0]
    return {'success': any(r['success'] for r in records),
            'target_lifted': bool(rise[:, names.index(target)].max() >= LIFT_M),
            'any_lifted': bool(rise.max() >= LIFT_M),
            'lifted_objects': [n for j, n in enumerate(names) if rise[:, j].max() >= LIFT_M],
            'initial_dist_target_m': float(dist[0]), 'min_dist_target_m': float(dist.min()),
            'net_drift_m': float(np.linalg.norm(net)), 'net_drift_max_axis_m': float(np.abs(net).max()),
            'records': len(records)}


def make_env(task, demo):
    import h5py
    import numpy as np
    import robosuite
    from libero.libero.envs import OffScreenRenderEnv
    sys.path.insert(0, str(ROOT / 'diagnostics'))
    from run_libero_native_interface_20261020 import relocate_xml
    with h5py.File(LIBERO90 / (task + '_demo.hdf5'), 'r') as f:
        initial = f[f'data/demo_{demo}/states'][0]
        xml = f[f'data/demo_{demo}'].attrs['model_file']
        instruction = json.loads(f['data'].attrs['problem_info'])['language_instruction']
    env = OffScreenRenderEnv(bddl_file_name=str(PACKAGE / 'bddl_files/libero_90' / (task + '.bddl')),
                             camera_heights=128, camera_widths=128, ignore_done=True, horizon=1000, control_freq=20)
    env.seed(20261103 + demo)
    env.reset()
    relocated, _ = relocate_xml(xml, Path(robosuite.__file__).parent, PACKAGE / 'assets')
    env.reset_from_xml_string(relocated)
    env.sim.reset()
    obs = env.set_init_state(initial)
    if np.max(np.abs(env.get_sim_state() - initial)) >= 1e-12 or env.check_success():
        raise ValueError('Initial state not restored exactly or already successful: ' + task)
    return env, obs, instruction


def record(env, obs):
    import numpy as np
    objects = {k[:-4]: np.asarray(v, float).tolist() for k, v in obs.items()
               if k.endswith('_pos') and not k.startswith('robot0_') and '_to_' not in k and np.shape(v) == (3,)}
    return {'eef': np.asarray(obs['robot0_eef_pos'], float).tolist(), 'objects': objects,
            'success': bool(env.check_success())}


class ViolaRunner:
    """作业 243465 的原生策略；与 242271 的本地评估相同的推理和执行方式。"""

    def __init__(self, checkpoint):
        import torch
        sys.path[:0] = [str(VIOLA_PACKAGE), str(VIOLA_PACKAGE / 'code')]
        from native_policy import NativeActionPolicy
        from frozen_visual_backbone import FrozenDinoVision, dino_config
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if (payload.get('format') != 'viola-native-policy-v1' or payload.get('update') != 8192
                or payload.get('action_contract') != 'native_osc_pose7_close_positive_20hz_v1'
                or payload.get('libero_data_used')):
            raise ValueError('Completed VIOLA native checkpoint (job 243465) required')
        self.model = NativeActionPolicy(payload['model_config'])
        self.model.load_state_dict(payload['state'], strict=True)
        self.model = self.model.cuda().requires_grad_(False).eval()
        self.vision = FrozenDinoVision(dino_config(DINO)).cuda().requires_grad_(False).eval()
        # 训练时第 0 句是 sort（"put the butter and the cream cheese in the bin"）
        if list(payload['tasks']) != ['sort', 'stack']:
            raise ValueError('Unexpected VIOLA task order')
        self.language = payload['language'][:1].cuda()
        self.language_mask = payload['attention_mask'][:1].cuda()
        self.normalizer = payload['normalizer']
        self.instruction = payload['tasks']['sort']
        self.seed_base = 0

    def reset(self, episode_index):
        self.seed_base = 1101 + episode_index * 1000
        self.calls = 0

    def step(self, env, obs, instruction, budget):
        import numpy as np
        import torch
        from native_data import proprio_features, prepare_pixels, decode_actions
        proprio = np.concatenate((obs['robot0_joint_pos'], obs['robot0_gripper_qpos']))
        features = torch.from_numpy(proprio_features(proprio, self.normalizer)[None]).cuda()
        with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            pixels = prepare_pixels(obs['agentview_image']).cuda()
            visual = self.vision(pixel_values=pixels).last_hidden_state
            context = self.model.context(visual, self.language, self.language_mask, features)
            seed = self.seed_base + self.calls
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            normalized = self.model.sample(context)[0].cpu().numpy()
        self.calls += 1
        commands = decode_actions(normalized, self.normalizer)
        ticks = 0
        for action in commands[:min(4, budget)]:
            obs, _, done, _ = env.step(action.copy())
            ticks += 1
        return obs, ticks


class B3Runner:
    """作业 241155 的 B3；与第3关相同的航点执行合同和未校准映射。"""

    def __init__(self, checkpoint):
        sys.path[:0] = [str(ROOT / 'deployment/patch_readout_v2'), str(ROOT / 'code'), str(ROOT / 'diagnostics')]
        from online_policy import load_policy
        from libero_waypoint_execution import WaypointExecutionContract
        execution = read(EXECUTION)
        kwargs = execution['constructor_kwargs'].copy()
        for name in ('target_times_seconds', 'output_scales'):
            kwargs[name] = tuple(kwargs[name])
        self.contract = WaypointExecutionContract(**kwargs)
        self.policy = load_policy(checkpoint, clip_dir=CLIP, dino_dir=DINO, mapping=read(MAPPING),
                                  device='cuda', sampling_seed=1101)
        self.instruction = None

    def reset(self, episode_index):
        self.policy.reset()
        self.command = None

    def step(self, env, obs, instruction, budget):
        from libero_waypoint_execution import execute_policy_chunk
        part = execute_policy_chunk(env, self.policy, obs, instruction, self.command, self.contract,
                                    native_step_budget=budget)
        self.policy.mark_executed(part['native_steps'])
        self.command = part['last_open_command']
        return part['observation'], part['native_steps']


def child(policy_name, checkpoint, out):
    started = time.monotonic()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      MUJOCO_GL='glfw', LIBERO_CONFIG_PATH=str(out / 'libero_config'),
                      MPLCONFIGDIR=str(ROOT / '.tmp/libero_matplotlib'), NUMBA_CACHE_DIR=str(ROOT / '.tmp/libero_numba'))
    report = {'execution_complete': False, 'policy': policy_name, 'checkpoint': str(checkpoint),
              'training_updates': 0, 'libero_data_used_for_training': False, 'formal_scoring_admitted': False,
              'episodes': [], 'errors': []}
    env = None
    try:
        import numpy as np
        import torch
        import yaml
        from PIL import Image
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        cfg = out / 'libero_config'
        cfg.mkdir()
        (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(PACKAGE),
            'bddl_files': str(PACKAGE / 'bddl_files'), 'init_states': str(PACKAGE / 'init_files'),
            'assets': str(PACKAGE / 'assets'), 'datasets': str(LIBERO90.parent)}), encoding='utf-8')
        runner = ViolaRunner(checkpoint) if policy_name == 'viola' else B3Runner(checkpoint)
        report['checkpoint_sha256'] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        index = 0
        for task in TASKS:
            target = target_object(task)
            for demo in DEMOS:
                env, obs, libero_instruction = make_env(task, demo)
                instruction = runner.instruction or libero_instruction
                if target not in record(env, obs)['objects']:
                    raise ValueError(f'Target {target} has no position observation in {task}')
                runner.reset(index)
                records, frames, ticks = [record(env, obs)], [Image.fromarray(obs['agentview_image'][::-1].copy())], 0
                for _ in range(CALLS):
                    obs, n = runner.step(env, obs, instruction, TICKS - ticks)
                    ticks += n
                    records.append(record(env, obs))
                    frames.append(Image.fromarray(obs['agentview_image'][::-1].copy()))
                    if records[-1]['success'] or ticks >= TICKS:
                        break
                folder = out / task / f'demo_{demo}'
                folder.mkdir(parents=True)
                write(folder / 'records.json', records)
                frames[0].save(folder / 'execution.gif', save_all=True, append_images=frames[1:], duration=200, loop=0)
                frames[-1].save(folder / 'final.png')
                episode = {'task': task, 'demo': demo, 'target': target, 'instruction_given': instruction,
                           'native_ticks': ticks, **episode_metrics(records, target)}
                report['episodes'].append(episode)
                write(out / 'report.json', report)
                print('EPISODE', json.dumps({k: episode[k] for k in ('task', 'demo', 'success', 'target_lifted',
                      'any_lifted', 'min_dist_target_m', 'net_drift_m')}), flush=True)
                env.close()
                env = None
                index += 1
        eps = report['episodes']
        report['summary'] = {'episodes': len(eps),
            **{k: sum(e[k] for e in eps) for k in ('success', 'target_lifted', 'any_lifted')},
            'mean_initial_dist_target_m': float(np.mean([e['initial_dist_target_m'] for e in eps])),
            'mean_min_dist_target_m': float(np.mean([e['min_dist_target_m'] for e in eps])),
            'mean_net_drift_m': float(np.mean([e['net_drift_m'] for e in eps]))}
        report['execution_complete'] = True
    except BaseException as e:
        report['errors'].append(type(e).__name__ + ': ' + str(e))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        write(out / 'report.json', report)
        if env is not None:
            env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy', choices=['viola', 'b3'], required=True)
    ap.add_argument('--checkpoint', type=Path, help='viola: runs/viola-native-<JOB>/policy.pt；b3 默认用 241155 的 B3')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    checkpoint = (a.checkpoint or (B3 if a.policy == 'b3' else None))
    if checkpoint is None:
        raise ValueError('--checkpoint required for viola')
    checkpoint, out = checkpoint.resolve(), a.output.resolve()
    if a.child:
        return child(a.policy, checkpoint, out)
    if not out.is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('Output must be under project reports/')
    files = [checkpoint, DINO / 'model.safetensors'] + [LIBERO90 / (t + '_demo.hdf5') for t in TASKS]
    roster = read(ROOT / 'deployment/libero_original_evaluation_v1/task_roster.json')
    formal = {r['task'] for r in roster}
    readiness = {'policy': a.policy, 'missing': [str(p) for p in files if not p.is_file()],
                 'tasks_in_formal40': [t for t in TASKS if t in formal], 'output_exists': out.exists(),
                 'targets': {t: target_object(t) for t in TASKS}, 'episodes': len(TASKS) * len(DEMOS),
                 'limits': {'calls': CALLS, 'native_ticks': TICKS, 'wall_seconds': WALL_SECONDS}}
    if not a.run:
        print(json.dumps(readiness, indent=2))
        return
    if readiness['missing'] or readiness['tasks_in_formal40'] or out.exists():
        raise ValueError('Not ready; no run started: ' + json.dumps(readiness))
    out.mkdir(parents=True)
    write(out / 'launch.json', readiness)
    cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--child', '--policy', a.policy,
           '--checkpoint', str(checkpoint), '--output', str(out)]
    with (out / 'console.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=WALL_SECONDS,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('Evaluation stopped; see console.log; no automatic retry')
    print('VIOLA_LIBERO_EVAL_COMPLETE', out / 'report.json')


if __name__ == '__main__':
    main()
