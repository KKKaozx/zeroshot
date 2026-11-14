"""本机评测 10 任务试跑的模型：官方 LIBERO-90 初始状态，多个回合同时跑。

每个任务用官方 .pruned_init 里的前 N 个初始状态（默认 50）。同时开 --parallel 个环境，
每次调用把这些环境的画面一起送进模型（采样 100 步的时间基本不随回合数增加），然后各自执行 4 步。
开始前先执行 10 步"不动、夹爪张开"让物体落稳，然后最多 400 个控制步，每步检查官方 BDDL 目标。
每个任务的结果单独存 task_<id>.json；中断后重跑同一命令会跳过已完成的任务。

用法（LIBERO 环境）：
  training_cache/libero_native_env_v1/Scripts/python.exe deployment/libero_suite_pilot_v1/evaluate_suite.py \
      --checkpoint <policy_30000.pt> --output reports/<新文件夹> [--episodes-per-task 50] [--parallel 10]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE / 'vendor')]
LIBERO_PKG = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'
SETTLE = 10
MAX_TICKS = 400
OPEN = -1.0


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--episodes-per-task', type=int, default=50); ap.add_argument('--parallel', type=int, default=10)
    ap.add_argument('--tasks', type=int, nargs='*'); ap.add_argument('--gifs-per-task', type=int, default=2)
    args = ap.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'reports'):
        raise ValueError('输出必须在项目 reports 下')
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / 'libero_config'; cfg.mkdir(exist_ok=True)
    import yaml
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(LIBERO_PKG), 'bddl_files': str(LIBERO_PKG / 'bddl_files'),
        'init_states': str(LIBERO_PKG / 'init_files'), 'assets': str(LIBERO_PKG / 'assets'),
        'datasets': str(ROOT.parent / 'dataset/LIBERO')}), encoding='utf-8')
    os.environ.update(MUJOCO_GL='glfw', LIBERO_CONFIG_PATH=str(cfg), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import numpy as np
    import torch
    from PIL import Image
    from native_policy import NativeActionPolicy
    from native_data import proprio_features, prepare_pixels, decode_actions
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from libero.libero.envs import OffScreenRenderEnv
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if payload.get('format') != 'libero90-suite-pilot-policy-v1':
        raise ValueError('需要 train_suite.py 存的 policy 文件')
    model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
    model = model.cuda().requires_grad_(False).eval()
    vision = FrozenDinoVision(dino_config(DINO)).cuda().requires_grad_(False).eval()
    language, lmask, normalizer, tasks = payload['language'].cuda(), payload['attention_mask'].cuda(), payload['normalizer'], payload['tasks']
    ck_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    meta = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': ck_sha, 'update': payload['update'],
            'episodes_per_task': args.episodes_per_task, 'parallel': args.parallel, 'settle_ticks': SETTLE, 'max_ticks': MAX_TICKS}
    write(out / 'evaluation_settings.json', meta)
    started = time.monotonic()
    for task in tasks:
        tid = task['task_id']
        if args.tasks and tid not in args.tasks:
            continue
        task_file = out / ('task_%d.json' % tid)
        if task_file.exists():
            print('SKIP task', tid, '(done)', flush=True); continue
        init_states = torch.load(LIBERO_PKG / task['init_states'], weights_only=False)
        init_states = np.asarray(init_states)
        count = min(args.episodes_per_task, len(init_states))
        envs = [OffScreenRenderEnv(bddl_file_name=str(LIBERO_PKG / task['bddl']), camera_heights=128, camera_widths=128,
                                   ignore_done=True, horizon=MAX_TICKS + SETTLE + 50, control_freq=20)
                for _ in range(min(args.parallel, count))]
        episodes = []
        t_task = time.monotonic()
        for group_start in range(0, count, len(envs)):
            ids = list(range(group_start, min(count, group_start + len(envs))))
            slots = []
            for env, ep in zip(envs, ids):
                env.seed(20261110 + ep); env.reset()
                obs = env.set_init_state(init_states[ep])
                for _ in range(SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, OPEN], dtype=np.float32))
                slot = {'env': env, 'episode': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [],
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if ep < args.gifs_per_task else None}
                slots.append(slot)
            active = [s for s in slots]
            call = 0
            while active:
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    k = len(active)
                    context = model.context(visual, language[tid].expand(k, -1, -1), lmask[tid].expand(k, -1),
                                            torch.from_numpy(proprio_features(proprio, normalizer)).cuda())
                    s_seed = 1101 + tid * 100000 + group_start * 1000 + call
                    torch.manual_seed(s_seed); torch.cuda.manual_seed_all(s_seed)
                    commands = decode_actions(model.sample(context).cpu().numpy(), normalizer)
                call += 1
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(4, MAX_TICKS - s['ticks'])]:
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        if s['env'].check_success():
                            s['success'] = True; break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if not s['success'] and s['ticks'] < MAX_TICKS:
                        still.append(s)
                active = still
            for s in slots:
                signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                ep = {'episode': s['episode'], 'success': s['success'], 'ticks': s['ticks'], 'calls': s['calls'],
                      'gripper_switches': int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0}
                episodes.append(ep)
                if s['frames'] is not None:
                    s['frames'][0].save(out / ('task%d_ep%d_%s.gif' % (tid, s['episode'], 'ok' if s['success'] else 'fail')),
                                        save_all=True, append_images=s['frames'][1:], duration=200, loop=0)
            print('TASK %d episodes %d-%d: %d/%d success  %.0f s' % (tid, ids[0], ids[-1], sum(e['success'] for e in episodes[-len(ids):]),
                                                                     len(ids), time.monotonic() - t_task), flush=True)
        for env in envs:
            env.close()
        result = {'task_id': tid, 'task': task['task'], 'instruction': task['instruction'], 'episodes': episodes,
                  'successes': sum(e['success'] for e in episodes), 'trials': len(episodes), 'seconds': time.monotonic() - t_task}
        write(task_file, result)
        print('TASK_DONE %d %s %d/%d' % (tid, task['task'], result['successes'], result['trials']), flush=True)
    done = [json.loads((out / ('task_%d.json' % t['task_id'])).read_text(encoding='utf-8'))
            for t in tasks if (out / ('task_%d.json' % t['task_id'])).exists()]
    summary = dict(meta, tasks_done=len(done), successes=sum(d['successes'] for d in done), trials=sum(d['trials'] for d in done),
                   per_task={d['task']: '%d/%d' % (d['successes'], d['trials']) for d in done},
                   seconds_this_run=time.monotonic() - started)
    summary['success_rate'] = summary['successes'] / max(1, summary['trials'])
    write(out / 'summary.json', summary)
    print('EVALUATED %d/%d (%.1f%%) over %d tasks' % (summary['successes'], summary['trials'], 100 * summary['success_rate'], len(done)), flush=True)


if __name__ == '__main__':
    main()
