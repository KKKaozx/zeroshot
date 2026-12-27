"""十个种子评测：Object / Goal × 不增强 / 换说法 × 种子 42-51，共 40 个模型。只评测，不训练。

每个任务 175 个回合：
  - 原指令 50 个：初始状态 0..49（和以前一样）；
  - 5 条测试换说法，每一条都在相同的初始状态 0..24 上各跑一次，共 125 个。
    （以前第 k 条只测状态 5k..5k+4，说法和状态混在一起；老师第十一封邮件要求改掉。）
随机种子、采样、步数上限、成功判定都直接用 evaluate_four_conditions.py（原样复制，没有修改）里的函数和常数，
所以同一任务、同一初始状态上，所有说法、所有模型都用同样的随机数。

另外每一步只读地记录（不影响动作和回合何时结束）：
  Goal  ：全部十个任务的目标条件，各自第一次成立是在第几步（十个任务场景相同）；
  Object：场景里每个物体第一次被放进篮子是在第几步。
回合仍然只在"自己的任务成功"或步数用完时结束。

本机小测：--runs-root <模型文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 --tasks 3 --smoke
集群：由 job.sh 调用，一个作业同时跑两个进程，每个进程一个模型。
"""
import argparse
import collections
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE / 'vendor')]
import evaluate_four_conditions as four  # noqa: E402

ORIGINAL_STATES = list(range(50))
PARAPHRASE_STATES = list(range(25))
RULE = 'original on states 0-49; each of the 5 held-out wordings on the same states 0-24'
STOP = {'flag': False}


def episode_plan(suite, task_id, smoke):
    g = four.SUITES.index(suite) * 10 + task_id
    orig, par = ([0, 1], [0, 5]) if smoke else (ORIGINAL_STATES, PARAPHRASE_STATES)
    eps = [{'kind': 'original', 'text': 0, 'init_state': s} for s in orig]
    eps += [{'kind': 'paraphrase', 'text': 1 + k, 'init_state': s} for k in range(four.PARAPHRASES) for s in par]
    for i, ep in enumerate(eps):
        ep['episode'] = i
        ep['seed'] = four.SEED_BASE + 1000 * g + ep['init_state']
    return eps


def rate(eps):
    return sum(bool(e['success']) for e in eps) / len(eps) if eps else None


def summarize_run(out, name, tasks_meta, settings):
    done = [four.read(out / ('task_%d.json' % t['task_id'])) for t in tasks_meta if (out / ('task_%d.json' % t['task_id'])).exists()]
    every = [e for d in done for e in d['episodes']]
    orig = [e for e in every if e['kind'] == 'original']; par = [e for e in every if e['kind'] == 'paraphrase']
    common = set(PARAPHRASE_STATES)
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta),
             original_rate=rate(orig), original_trials=len(orig),
             original_rate_states_0_24=rate([e for e in orig if e['init_state'] in common]),
             paraphrase_rate=rate(par), paraphrase_trials=len(par),
             goal_check_mismatches=sum(d['goal_check_mismatches'] for d in done),
             per_task=[{'task_id': d['task_id'], 'task': d['task'],
                        'original_rate': rate([e for e in d['episodes'] if e['kind'] == 'original']),
                        'original_rate_states_0_24': rate([e for e in d['episodes'] if e['kind'] == 'original' and e['init_state'] in common]),
                        'paraphrase_rate': rate([e for e in d['episodes'] if e['kind'] == 'paraphrase']),
                        'per_wording': [rate([e for e in d['episodes'] if e['text'] == k]) for k in range(1, 1 + four.PARAPHRASES)]}
                       for d in done])
    four.write(out / 'summary.json', s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', type=Path, required=True, help='<runs-root>/<运行名>/policy_final.pt')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--names', nargs='*', default=[])
    ap.add_argument('--parallel', type=int, default=20)
    ap.add_argument('--tasks', type=int, nargs='*', help='只评测这些任务（调试用）')
    ap.add_argument('--max-seconds', type=float, default=10 * 3600, help='超过就不再开始新任务')
    ap.add_argument('--smoke', action='store_true', help='每任务 2 个原指令 + 10 个换说法回合，最多 40 步')
    ap.add_argument('--check-only', action='store_true', help='只检查文件和冻结编码器（CPU，不仿真）')
    args = ap.parse_args(); started = time.monotonic()
    signal.signal(signal.SIGUSR1 if hasattr(signal, 'SIGUSR1') else signal.SIGTERM, lambda *_: STOP.update(flag=True))
    proto = four.read(HERE / 'protocol.json'); local = os.name == 'nt'
    if local:
        args.parallel = min(args.parallel, 2)   # 本机内存有限，最多 2 个环境
    root = Path(proto['local_project']) if local else Path('/projects/Zeroshot')
    libero_root = (root / (proto['local_libero_root'] if local else 'libero_runtime_v1')).resolve()
    dino = Path(proto['local_dino_assets']) if local else root / proto['dino_assets']
    clip = Path(proto['local_clip_assets']) if local else root / proto['clip_assets']
    base = libero_root / 'libero/libero'
    texts = four.read(HERE / 'eval_texts.json')
    if args.check_only:
        from frozen_encoders import check_assets
        for r in texts['tasks']:
            if four.sha(base / r['bddl']) != r['bddl_sha256'] or four.sha(base / r['init_states']) != r['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + r['task'])
        check_assets(dino, clip, proto['text_binding'])
        names = [n for g in four.read(HERE / 'groups.json')['groups'] for n in g['names']]
        ready = [n for n in names if (args.runs_root / n / 'policy_final.pt').is_file() and (args.runs_root / n / 'report.json').is_file()
                 and four.read(args.runs_root / n / 'report.json').get('execution_complete')]
        import yaml, PIL, transformers  # noqa: F401
        print('CHECK OK: BDDL, init states and DINO/CLIP match; trained models ready: %d / %d' % (len(ready), len(names)), flush=True)
        return 0
    if not args.names:
        raise ValueError('需要 --names')
    args.output_root = args.output_root.resolve()
    cfg = args.output_root / '_libero_config' / args.names[0]; cfg.mkdir(parents=True, exist_ok=True)   # 每个进程用自己的配置文件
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
    import libero.libero.envs.bddl_utils as BDDLUtils
    if not torch.cuda.is_available():
        raise RuntimeError('需要 GPU')
    torch.backends.cudnn.benchmark = False
    weights = check_assets(dino, clip, proto['text_binding'])
    config = CLIPTextConfig.from_dict(four.read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text_model = restore_text(CLIPTextModel(config), weights).cuda().requires_grad_(False).eval()
    amask = torch.tensor(texts['attention_mask'], device='cuda')
    with torch.no_grad():
        all_language = text_model(input_ids=torch.tensor(texts['input_ids'], device='cuda'), attention_mask=amask).last_hidden_state.float()
    del text_model, weights; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    rows = {(r['suite'], r['task_id']): r for r in texts['tasks']}
    goals_of = lambda r: BDDLUtils.robosuite_parse_problem(str(base / r['bddl']))['goal_state']
    print('EVAL ten seeds', args.names, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for name in args.names:
        out = args.output_root / name; out.mkdir(exist_ok=True)
        policy = args.runs_root / name / 'policy_final.pt'; report = args.runs_root / name / 'report.json'
        if not policy.is_file() or not report.is_file() or not four.read(report).get('execution_complete'):
            raise FileNotFoundError('模型还没训练完成: ' + str(policy))
        payload = torch.load(policy, map_location='cpu', weights_only=False)
        if payload.get('format') != 'libero-four-conditions-policy-v1' or payload['run']['name'] != name:
            raise ValueError('不是四条件训练的 policy 文件: ' + str(policy))
        suite = payload['run']['suite']; tasks_meta = payload['tasks']
        model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
        model = model.cuda().requires_grad_(False).eval(); normalizer = payload['normalizer']
        max_ticks = 40 if args.smoke else four.MAX_TICKS[suite]
        settings = {'policy': str(policy), 'policy_sha256': four.sha(policy), 'run_info': payload['run'], 'update': payload['update'],
                    'suite': suite, 'episode_rule': RULE, 'max_ticks': max_ticks, 'settle_ticks': four.SETTLE,
                    'execute_per_sample': four.EXECUTE, 'parallel': args.parallel, 'smoke': args.smoke,
                    'eval_texts_sha256': four.sha(HERE / 'eval_texts.json'), 'mujoco_gl': os.environ['MUJOCO_GL']}
        old = out / 'evaluation_settings.json'
        if old.exists() and any(four.read(old)[k] != settings[k] for k in ('policy_sha256', 'episode_rule', 'max_ticks', 'eval_texts_sha256', 'smoke')):
            raise ValueError('输出文件夹里已有不同设置的评测结果，不混在一起: %s' % out)
        four.write(old, settings)
        for t in tasks_meta:   # 原指令的文字编码必须和训练时完全一致
            r = rows[(suite, t['task_id'])]
            if r['texts'][0] != t['instruction'] or r['texts'][1:] != t['test_paraphrases'] or r['bddl'] != t['bddl']:
                raise ValueError('评测指令和训练包不一致: %s/%d' % (suite, t['task_id']))
            row = r['text_rows'][0]; n = int(amask[row].sum()); m = int(payload['attention_mask'][t['task_id']].sum())
            diff = (all_language[row, :n].cpu() - payload['language'][t['task_id'], :m]).abs().max().item() if n == m else float('inf')
            if diff > 1e-3:
                raise ValueError('原指令的文字编码和训练时不同（差 %.2g）: %s' % (diff, t['instruction']))
        for t in tasks_meta:
            tid = t['task_id']
            if args.tasks is not None and tid not in args.tasks:
                continue
            task_file = out / ('task_%d.json' % tid)
            if task_file.exists():
                print('SKIP', name, 'task', tid, '(done)', flush=True); continue
            if time.monotonic() - started > args.max_seconds or STOP['flag']:
                print('STOPPED (time limit) before', name, 'task', tid, flush=True)
                summarize_run(out, name, tasks_meta, settings); return 3
            r = rows[(suite, tid)]; bddl = base / t['bddl']; init_file = base / t['init_states']
            if four.sha(bddl) != t['bddl_sha256'] or four.sha(init_file) != t['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + t['task'])
            init_states = np.asarray(torch.load(init_file, weights_only=False))
            plan = episode_plan(suite, tid, args.smoke)
            lang = all_language[r['text_rows']]; lmask = amask[r['text_rows']]
            envs = []
            for _ in range(min(args.parallel, len(plan))):
                try:
                    envs.append(OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                                   ignore_done=True, horizon=max_ticks + four.SETTLE + 50, control_freq=20))
                except Exception as e:   # 内存不够时少开几个环境
                    if not envs:
                        raise
                    print('only %d environments (%s)' % (len(envs), str(e)[:80]), flush=True); break
            # 要记录的条件：{名字: 目标条件列表}；own 是自己的任务
            if suite == 'libero_goal':
                watch = {str(k): goals_of(rows[(suite, k)]) for k in range(10)}; own = str(tid)
            else:
                (verb, own, basket), = goals_of(r)
                watch = {o: [[verb, o, basket]] for o in envs[0].env.objects_dict if not o.startswith('basket')}
            known = set(envs[0].env.object_states_dict)
            if own not in watch or any(x not in known for g in watch.values() for st in g for x in st[1:]):
                raise ValueError('要记录的目标条件里有场景中不存在的物体: %s' % watch)
            pending = collections.deque(plan); free = list(envs); active = []; results = []; mismatches = 0; t0 = time.monotonic()

            def holds(env):
                return [w for w, g in watch.items() if all(env.env._eval_predicate(st) for st in g)]

            def start(env, ep):
                env.seed(ep['seed']); env.reset(); obs = env.set_init_state(init_states[ep['init_state']])
                for _ in range(four.SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))
                gif = ep['init_state'] == 0
                return {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [],
                        'first': {w: 0 for w in holds(env)}, 'now': [], 'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0,
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if gif else None}
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                idx = torch.tensor([s['ep']['text'] for s in active], device='cuda')
                noise = torch.stack([four.episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    context = model.context(visual, lang[idx], lmask[idx], torch.from_numpy(proprio_features(proprio, normalizer)).cuda())
                    commands = decode_actions(four.sample_with_noise(model, context, noise).cpu().numpy(), normalizer)
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(four.EXECUTE, max_ticks - s['ticks'])]:
                        before = s['obs']['robot0_eef_pos']
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before))
                        s['now'] = holds(s['env'])
                        for w in s['now']:
                            s['first'].setdefault(w, s['ticks'])
                        s['success'] = bool(s['env'].check_success())
                        mismatches += s['success'] != (own in s['now'])
                        if s['success']:
                            break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if not s['success'] and s['ticks'] < max_ticks:
                        still.append(s); continue
                    signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                    results.append(dict(s['ep'], instruction=r['texts'][s['ep']['text']], success=s['success'], ticks=s['ticks'], calls=s['calls'],
                                        gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                        eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'],
                                        first_tick=s['first'], true_at_end=s['now']))
                    free.append(s['env'])
                    if s['frames'] is not None:
                        s['frames'][0].save(out / ('task%d_text%d_state0_%s.gif' % (tid, s['ep']['text'], 'ok' if s['success'] else 'fail')),
                                            save_all=True, append_images=s['frames'][1:], duration=200, loop=0)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            four.write(task_file, {'task_id': tid, 'task': t['task'], 'suite': suite, 'texts': r['texts'], 'own': own, 'watched': watch,
                                   'goal_check_mismatches': int(mismatches), 'episodes': results, 'environments': len(envs),
                                   'seconds': time.monotonic() - t0, 'env_ticks': sum(e['ticks'] for e in results)})
            orig = [e for e in results if e['kind'] == 'original']; par = [e for e in results if e['kind'] == 'paraphrase']
            other = sum(not e['success'] and any(w != own for w in e['first_tick']) for e in par)
            print('TASK_DONE %s task %d  original %d/%d  paraphrase %d/%d  failed-but-did-another %d  %.0f s  %d envs  %.4f s/tick' % (
                name, tid, sum(e['success'] for e in orig), len(orig), sum(e['success'] for e in par), len(par), other,
                time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize_run(out, name, tasks_meta, settings)
        print('RUN_DONE %s  original %s  original(0-24) %s  paraphrase %s  (%d/%d tasks)' % (
            name, s['original_rate'], s['original_rate_states_0_24'], s['paraphrase_rate'], s['tasks_done'], len(tasks_meta)), flush=True)
        del model; torch.cuda.empty_cache()
    print('EVAL DONE  %.0f s' % (time.monotonic() - started), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
