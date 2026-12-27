"""LIBERO-90 预实验模型（作业 1733730，60,000 次更新）在 LIBERO 正式套件上的零样本评测（2026-12-15）。

这个模型只在 10 个 LIBERO-90 任务上训练过（都不在正式的 40 个任务里），画面和机器人和正式套件完全一样。
它和 VIOLA 模型（作业 243465）、四条件"不增强"模型放在一起，比较"画面像但任务不同"时能迁移多少。

和四条件评测的"原指令"部分、以及 VIOLA 评测用完全相同的初始状态、随机种子、扩散噪声、步数和执行方式
（直接调用 evaluate_four_conditions.py 里的函数）。每个任务 50 个回合，单独存 task_<id>.json，中断后重跑跳过已完成的任务。

  集群：由 job.sh 调用
  本机小测：training_cache/libero_native_env_v1/Scripts/python.exe -X utf8 deployment/libero90_to_suites_v1/evaluate_libero90_suites.py \
      --policy reports/libero_suite_pilot_1733730/policy_60000.pt --output-root reports/libero90_to_suites_smoke_20261215 \
      --suites libero_goal --tasks 0 --parallel 2 --smoke
"""
import argparse
import collections
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE / 'vendor')]
import evaluate_four_conditions as four  # noqa: E402  只用它的函数和常数，不运行它的 main

POLICY_SHA256 = '62e30d00cedbb9da6d9ea059903e82f563d42eb74437b0eaa17591e5d4165316'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal']
LIFT_M = 0.05


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(out, task_ids, settings):
    done = [four.read(out / ('task_%d.json' % t)) for t in task_ids if (out / ('task_%d.json' % t)).exists()]
    eps = [e for d in done for e in d['episodes']]
    with_target = [e for e in eps if e['target_lifted'] is not None]
    s = dict(settings, tasks_done=len(done), complete=len(done) == len(task_ids), episodes=len(eps),
             successes=sum(e['success'] for e in eps), success_rate=mean([e['success'] for e in eps]),
             episodes_with_target_position=len(with_target), target_lifted=sum(e['target_lifted'] for e in with_target),
             mean_min_dist_target_m=mean([e['min_dist_target_m'] for e in eps]),
             mean_initial_dist_target_m=mean([e['initial_dist_target_m'] for e in eps]),
             mean_eef_displacement_m=mean([e['eef_displacement'] for e in eps]), mean_eef_path_m=mean([e['eef_path'] for e in eps]),
             per_task=[{'task_id': d['task_id'], 'task': d['task'], 'target': d['target'], 'episodes': len(d['episodes']),
                        'successes': sum(e['success'] for e in d['episodes'])} for d in done])
    four.write(out / 'summary.json', s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policy', type=Path, required=True, help='policy_60000.pt（sha256 必须和记录一致）')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--suites', nargs='*', default=SUITES, choices=SUITES)
    ap.add_argument('--tasks', type=int, nargs='*', help='只评测这些任务（调试用）')
    ap.add_argument('--libero-root', type=Path); ap.add_argument('--dino-assets', type=Path); ap.add_argument('--clip-assets', type=Path)
    ap.add_argument('--parallel', type=int, default=20)
    ap.add_argument('--max-seconds', type=float, default=10 * 3600, help='超过就不再开始新任务')
    ap.add_argument('--smoke', action='store_true', help='每个任务 2 个回合，最多 40 步')
    ap.add_argument('--check-only', action='store_true', help='只检查文件和冻结编码器（CPU，不仿真）')
    args = ap.parse_args()
    started = time.monotonic()
    proto = four.read(HERE / 'protocol.json')
    local = os.name == 'nt'
    if local:
        args.parallel = min(args.parallel, 2)   # 本机内存有限（2026-12-02 死机过），最多 2 个环境
    root_default = Path(proto['local_project']) if local else Path('/projects/Zeroshot')
    libero_root = (args.libero_root or (root_default / (proto['local_libero_root'] if local else 'libero_runtime_v1'))).resolve()
    dino = args.dino_assets or Path(proto['local_dino_assets'] if local else '/projects/Zeroshot/' + proto['dino_assets'])
    clip = args.clip_assets or Path(proto['local_clip_assets'] if local else '/projects/Zeroshot/' + proto['clip_assets'])
    base = libero_root / 'libero/libero'
    for sub in ('bddl_files', 'init_files', 'assets'):
        if not (base / sub).is_dir():
            raise FileNotFoundError('LIBERO 文件夹不对: ' + str(base / sub))
    if four.sha(args.policy) != POLICY_SHA256:
        raise ValueError('policy 文件和 1733730 的 policy_60000.pt 记录不同: ' + str(args.policy))
    texts = four.read(HERE / 'eval_texts.json')
    if args.check_only:   # 登录节点 CPU 检查
        from frozen_encoders import check_assets
        for r in texts['tasks']:
            if r['suite'] in args.suites and (four.sha(base / r['bddl']) != r['bddl_sha256'] or four.sha(base / r['init_states']) != r['init_states_sha256']):
                raise ValueError('BDDL 或初始状态文件不同: ' + r['task'])
        check_assets(dino, clip, proto['text_binding'])
        import yaml, PIL, transformers  # noqa: F401
        print('CHECK OK: policy sha256 matches, BDDL and init states match, DINO/CLIP assets match; suites', args.suites, flush=True)
        return 0
    out_root = args.output_root.resolve(); out_root.mkdir(parents=True, exist_ok=True)
    cfg = out_root / '_libero_config'; cfg.mkdir(exist_ok=True)
    import yaml
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'),
        'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'), 'datasets': str(cfg)}), encoding='utf-8')
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.environ.setdefault('MUJOCO_GL', 'glfw' if local else 'egl')
    if not local:
        os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    sys.path.insert(0, str(libero_root))
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTextConfig
    from native_policy import NativeActionPolicy
    from native_data import proprio_features, prepare_pixels, decode_actions
    from frozen_encoders import check_assets, restore_text
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from libero.libero.envs import OffScreenRenderEnv
    if not torch.cuda.is_available():
        raise RuntimeError('需要 GPU')
    torch.backends.cudnn.benchmark = False
    payload = torch.load(args.policy, map_location='cpu', weights_only=False)
    if (payload.get('format') != 'libero90-suite-pilot-policy-v1' or payload.get('update') != 60000
            or payload.get('action_contract') != 'native_osc_pose7_close_positive_20hz_v1' or len(payload['tasks']) != 10):
        raise ValueError('不是 1733730 的 60,000 次模型')
    final = {(r['suite'], r['task']) for r in texts['tasks']}
    if any(t['task'] in {name for _, name in final} for t in payload['tasks']):
        raise ValueError('预实验任务和正式 40 个任务重叠，不能算零样本')
    model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
    model = model.cuda().requires_grad_(False).eval(); normalizer = payload['normalizer']
    weights = check_assets(dino, clip, proto['text_binding'])
    config = CLIPTextConfig.from_dict(four.read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text_model = restore_text(CLIPTextModel(config), weights).cuda().requires_grad_(False).eval()
    ids = torch.tensor(texts['input_ids'], device='cuda'); amask = torch.tensor(texts['attention_mask'], device='cuda')
    with torch.no_grad():
        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()
    del text_model; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    print('EVAL libero90 pilot 60k  suites', args.suites, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for suite in args.suites:
        rows = {r['task_id']: r for r in texts['tasks'] if r['suite'] == suite}
        out = out_root / suite; out.mkdir(exist_ok=True)
        max_ticks = 40 if args.smoke else four.MAX_TICKS[suite]
        settings = {'policy': str(args.policy), 'policy_sha256': POLICY_SHA256, 'policy_training': 'job 1733730, 10 LIBERO-90 tasks, 60000 updates',
                    'final_suite_data_used_for_training': False, 'suite': suite, 'text_mode': 'libero_original',
                    'max_ticks': max_ticks, 'settle_ticks': four.SETTLE, 'execute_per_sample': four.EXECUTE,
                    'parallel': args.parallel, 'smoke': args.smoke, 'lift_threshold_m': LIFT_M,
                    'eval_texts_sha256': four.sha(HERE / 'eval_texts.json')}
        old = out / 'evaluation_settings.json'
        if old.exists() and any(four.read(old)[k] != settings[k] for k in ('policy_sha256', 'max_ticks', 'smoke', 'eval_texts_sha256')):
            raise ValueError('输出文件夹里已有不同设置的结果: ' + str(out))
        four.write(old, settings)
        for tid in sorted(rows):
            if args.tasks and tid not in args.tasks:
                continue
            task_file = out / ('task_%d.json' % tid)
            if task_file.exists():
                print('SKIP', suite, 'task', tid, flush=True); continue
            if time.monotonic() - started > args.max_seconds:
                print('TIME_LIMIT: not starting', suite, 'task', tid, flush=True); return 0
            r = rows[tid]; bddl = base / r['bddl']; init_file = base / r['init_states']
            if four.sha(bddl) != r['bddl_sha256'] or four.sha(init_file) != r['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件不同: ' + r['task'])
            init_states = np.asarray(torch.load(init_file, weights_only=False))
            plan = [e for e in four.episode_plan(suite, tid, args.smoke) if e['kind'] == 'original']
            row = r['text_rows'][0]
            lang, lmask, given = all_language[row:row + 1], amask[row:row + 1], r['texts'][0]
            envs = []
            for _ in range(min(args.parallel, len(plan))):
                try:
                    envs.append(OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128, ignore_done=True,
                                                   horizon=max_ticks + four.SETTLE + 50, control_freq=20))
                except Exception as e:
                    if not envs:
                        raise
                    print('only %d environments (%s)' % (len(envs), str(e)[:80]), flush=True); break
            target = envs[0].obj_of_interest[0]
            pending = collections.deque(plan); free = list(envs); active = []; results = []; t0 = time.monotonic()

            def track(s):
                key = target + '_pos'
                if key in s['obs']:
                    s['dist'].append(float(np.linalg.norm(s['obs'][key] - s['obs']['robot0_eef_pos']))); s['height'].append(float(s['obs'][key][2]))

            def start(env, ep):
                env.seed(ep['seed']); env.reset(); obs = env.set_init_state(init_states[ep['init_state']])
                for _ in range(four.SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))
                s = {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'eef0': obs['robot0_eef_pos'].copy(),
                     'path': 0.0, 'grip': [], 'dist': [], 'height': [],
                     'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if ep['init_state'] == 0 else None}
                track(s); return s
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                n = len(active)
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                noise = torch.stack([four.episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    context = model.context(visual, lang.expand(n, -1, -1), lmask.expand(n, -1), torch.from_numpy(proprio_features(proprio, normalizer)).cuda())
                    commands = decode_actions(four.sample_with_noise(model, context, noise).cpu().numpy(), normalizer)
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(four.EXECUTE, max_ticks - s['ticks'])]:
                        before = s['obs']['robot0_eef_pos']
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before)); track(s)
                        if s['env'].check_success():
                            s['success'] = True; break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if not s['success'] and s['ticks'] < max_ticks:
                        still.append(s); continue
                    signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                    results.append(dict(s['ep'], instruction=given, success=bool(s['success']), ticks=s['ticks'], calls=s['calls'],
                                        gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                        eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'],
                                        initial_dist_target_m=s['dist'][0] if s['dist'] else None, min_dist_target_m=min(s['dist']) if s['dist'] else None,
                                        target_lifted=bool(max(s['height']) - s['height'][0] >= LIFT_M) if s['height'] else None))
                    free.append(s['env'])
                    if s['frames'] is not None:
                        s['frames'][0].save(out / ('task%d_state0_%s.gif' % (tid, 'ok' if s['success'] else 'fail')), save_all=True,
                                            append_images=s['frames'][1:], duration=200, loop=0)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            four.write(task_file, {'task_id': tid, 'task': r['task'], 'suite': suite, 'target': target, 'instruction_given': given,
                                   'episodes': results, 'seconds': time.monotonic() - t0, 'environments': len(envs),
                                   'env_ticks': sum(e['ticks'] for e in results)})
            print('TASK_DONE %s task %d  success %d/%d  lifted %s  %.0f s  %d envs  %.4f s/tick' % (
                suite, tid, sum(e['success'] for e in results), len(results),
                sum(bool(e['target_lifted']) for e in results) if results[0]['target_lifted'] is not None else '-',
                time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize(out, sorted(rows), settings)
        print('RUN_DONE %s  success %d/%d  (%d/10 tasks)' % (suite, s['successes'], s['episodes'], s['tasks_done']), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
