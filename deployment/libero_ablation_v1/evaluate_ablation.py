"""消融评测。由 evaluate_four_conditions.py 打补丁生成（tools/build_libero_ablation_v1.py），回合、随机数和判定与旧评测完全相同。
名字写成 <运行名>@<更新次数> 时评测中间模型：只用原指令、初始状态 0-9（学习曲线）。下面是原程序的说明。

四条件正式评测：每个模型、每个任务 75 个回合（本机和集群都能跑）。

每个任务：
  - 原指令 50 个回合：官方 .pruned_init 初始状态 0..49；
  - 5 条测试换说法（训练中没出现过）各 5 个回合：第 k 条用初始状态 5k..5k+4，即 25 个回合覆盖状态 0..24。
配对：回合的随机种子（环境种子和扩散采样噪声）只由"套件、任务、初始状态"决定，和条件、训练种子、指令、
并行方式都无关。所以同一初始状态上，换说法回合和原指令回合、以及 4 种条件之间，都用完全相同的随机数。
开始前先执行 10 步"不动、夹爪张开"让物体落稳，然后最多按官方步数（Spatial 220、Object 280、Goal 300、LIBERO-10 520）
执行，每步检查官方 BDDL 目标。每次采样执行 4 步再重新观察，不做平滑。

同时开 --parallel 个环境；一个回合结束就换下一个回合进来。每个任务的结果单独存 <输出>/<运行名>/task_<id>.json，
中断后重跑会跳过已完成的任务（同一任务重跑结果相同）。

用法：
  本机： training_cache/libero_native_env_v1/Scripts/python.exe deployment/libero_four_conditions_eval_v1/evaluate_four_conditions.py \
           --runs-root <放 policy 的文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 [...]
  集群： 由 job_eval.sh 调用（--chunk K）
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE / 'vendor')]
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
MAX_TICKS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
SETTLE = 10
OPEN = -1.0
EXECUTE = 4
ORIGINAL_EPISODES = 50
PARAPHRASES = 5
EPISODES_PER_PARAPHRASE = 5
SEED_BASE = 20261112
STOP = {'flag': False}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    tmp = Path(str(p) + '.tmp')
    tmp.write_text(json.dumps(v, indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def episode_plan(suite, task_id, smoke, curve=False):
    """本任务的全部回合。seed 只由套件、任务、初始状态决定（配对）。"""
    g = SUITES.index(suite) * 10 + task_id
    eps = []
    n_orig, n_par = (2, 1) if smoke else (ORIGINAL_EPISODES, EPISODES_PER_PARAPHRASE)
    for s in range(n_orig):
        eps.append({'kind': 'original', 'text': 0, 'init_state': s})
    for k in range(PARAPHRASES):
        for e in range(n_par):
            eps.append({'kind': 'paraphrase', 'text': 1 + k, 'init_state': EPISODES_PER_PARAPHRASE * k + e})
    if curve:
        eps = [e for e in eps if e['kind'] == 'original' and e['init_state'] < 10]
    for i, ep in enumerate(eps):
        ep['episode'] = i
        ep['seed'] = SEED_BASE + 1000 * g + ep['init_state']
    return eps


def sample_with_noise(model, context, noise):
    """与 NativeActionPolicy.sample 相同的 DDPM 采样，但噪声由每个回合自己的生成器给出（和并行方式无关）。"""
    import torch
    value = noise[:, 0]
    for step in reversed(range(100)):
        ts = torch.full((len(context),), step, device=context.device, dtype=torch.long)
        clean = model.diffusion_decoder(value, ts, context).clamp(-1, 1)
        value = model.posterior_x0[step] * clean + model.posterior_xt[step] * value
        if step:
            value = value + model.posterior_variance[step].sqrt() * noise[:, 100 - step]
    return value.clamp(-1, 1)


def episode_noise(seed, call):
    import torch
    g = torch.Generator().manual_seed(seed * 1000 + call)
    return torch.randn((100, 16, 7), generator=g)


def summarize_run(out, name, tasks_meta, settings):
    done = []
    for t in tasks_meta:
        f = out / ('task_%d.json' % t['task_id'])
        if f.exists():
            done.append(read(f))
    per_task = []
    for d in done:
        eps = d['episodes']
        orig = [e for e in eps if e['kind'] == 'original']
        par = [e for e in eps if e['kind'] == 'paraphrase']
        states = {e['init_state'] for e in par}
        orig_same = [e for e in orig if e['init_state'] in states]
        per_task.append({'task_id': d['task_id'], 'task': d['task'],
                         'original': '%d/%d' % (sum(e['success'] for e in orig), len(orig)),
                         'paraphrase': '%d/%d' % (sum(e['success'] for e in par), len(par)),
                         'original_on_paraphrase_states': '%d/%d' % (sum(e['success'] for e in orig_same), len(orig_same)),
                         'per_paraphrase': [sum(e['success'] for e in par if e['text'] == k) for k in range(1, 1 + PARAPHRASES)]})
    def rate(kind, same=False):
        s = n = 0
        for d in done:
            eps = d['episodes']
            states = {e['init_state'] for e in eps if e['kind'] == 'paraphrase'}
            for e in eps:
                if e['kind'] == kind and (not same or e['init_state'] in states):
                    s += e['success']; n += 1
        return s, n
    o, on = rate('original'); p, pn = rate('paraphrase'); q, qn = rate('original', True)
    summary = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta),
                   original_successes=o, original_trials=on, original_rate=o / on if on else None,
                   paraphrase_successes=p, paraphrase_trials=pn, paraphrase_rate=p / pn if pn else None,
                   original_on_paraphrase_states_rate=q / qn if qn else None,
                   paraphrase_gap=(p / pn - q / qn) if pn and qn else None, per_task=per_task)
    write(out / 'summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, required=True, help='<runs-root>/<运行名>/policy_final.pt')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--chunk', type=int); ap.add_argument('--names', nargs='*')
    ap.add_argument('--libero-root', type=Path, help='包含 libero/libero/{bddl_files,init_files,assets} 的文件夹')
    ap.add_argument('--dino-assets', type=Path); ap.add_argument('--clip-assets', type=Path)
    ap.add_argument('--parallel', type=int, default=10)
    ap.add_argument('--tasks', type=int, nargs='*', help='只评测这些任务（调试用）')
    ap.add_argument('--max-seconds', type=float, default=10 * 3600, help='超过就不再开始新任务')
    ap.add_argument('--gifs-per-task', type=int, default=1, help='保存原指令前几个回合的 GIF')
    ap.add_argument('--smoke', action='store_true', help='本机小测：每任务 2 个原指令 + 5 个换说法回合，最多 40 步')
    ap.add_argument('--check-only', action='store_true', help='只检查文件和冻结编码器（CPU，不仿真）')
    args = ap.parse_args()
    started = time.monotonic()
    signal.signal(signal.SIGUSR1 if hasattr(signal, 'SIGUSR1') else signal.SIGTERM, lambda *_: STOP.update(flag=True))
    proto = read(HERE / 'eval_protocol.json')
    local = os.name == 'nt'
    root_default = Path(proto['local_project']) if local else Path('/projects/Zeroshot')
    libero_root = (args.libero_root or (root_default / (proto['local_libero_root'] if local else 'libero_runtime_v1'))).resolve()
    dino = args.dino_assets or Path(proto['local_dino_assets'] if local else '/projects/Zeroshot/' + proto['dino_assets'])
    clip = args.clip_assets or Path(proto['local_clip_assets'] if local else '/projects/Zeroshot/' + proto['clip_assets'])
    if args.chunk is not None:
        chunk = read(HERE / 'eval_chunks.json')['chunks'][args.chunk]
        assert chunk['index'] == args.chunk
        names = chunk['names']
    else:
        names = args.names or []
    if not names:
        raise ValueError('需要 --chunk 或 --names')
    base = libero_root / 'libero/libero'
    for sub in ('bddl_files', 'init_files', 'assets'):
        if not (base / sub).is_dir():
            raise FileNotFoundError('LIBERO 文件夹不对: ' + str(base / sub))
    if args.check_only:   # 登录节点 CPU 检查：不导入仿真（登录节点没有 EGL），不用 GPU
        from frozen_encoders import check_assets
        texts = read(HERE / 'eval_texts.json')
        for r in texts['tasks']:
            if sha(base / r['bddl']) != r['bddl_sha256'] or sha(base / r['init_states']) != r['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + r['task'])
        check_assets(dino, clip, proto['text_binding'])
        import yaml, PIL, transformers  # noqa: F401
        print('CHECK OK: 40 tasks, BDDL and init states match, DINO/CLIP assets match; eval chunk names', names, flush=True)
        return 0
    args.output_root = args.output_root.resolve(); args.output_root.mkdir(parents=True, exist_ok=True)
    cfg = args.output_root / '_libero_config' / names[0].replace('@', '_'); cfg.mkdir(parents=True, exist_ok=True)   # 两个进程各用各的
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
    from visual_encoders import load_vision
    from libero.libero.envs import OffScreenRenderEnv
    if not torch.cuda.is_available():
        raise RuntimeError('需要 GPU')
    torch.backends.cudnn.benchmark = False
    texts = read(HERE / 'eval_texts.json')
    text_weights = check_assets(dino, clip, proto['text_binding'])
    config = CLIPTextConfig.from_dict(read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text_model = restore_text(CLIPTextModel(config), text_weights).cuda().requires_grad_(False).eval()
    ids = torch.tensor(texts['input_ids'], device='cuda'); amask = torch.tensor(texts['attention_mask'], device='cuda')
    with torch.no_grad():
        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()
    del text_model; torch.cuda.empty_cache()
    vision = encoder = None
    print('EVAL', names, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for name in names:
        out = args.output_root / name; out.mkdir(exist_ok=True)
        run_name, _, step = name.partition('@')
        final = read(args.runs_root / run_name / 'report.json').get('optimizer_updates') if (args.runs_root / run_name / 'report.json').is_file() else None
        policy = args.runs_root / run_name / ('policy_%s.pt' % step if step and int(step) != final else 'policy_final.pt')
        report = args.runs_root / run_name / 'report.json'
        if not policy.is_file() or not report.is_file() or not read(report).get('execution_complete'):
            raise FileNotFoundError('模型还没训练完成: ' + str(policy))
        payload = torch.load(policy, map_location='cpu', weights_only=False)
        if payload.get('format') != 'libero-four-conditions-policy-v1' or payload['run']['name'] != run_name or (step and payload['update'] != int(step)):
            raise ValueError('不是这次训练的 policy 文件: ' + str(policy))
        suite = payload['run']['suite']
        if payload['encoder'] != encoder:
            vision = None; torch.cuda.empty_cache()
            encoder = payload['encoder']; vision = load_vision(encoder, dino, clip)
        tasks_meta = payload['tasks']
        rows = {(r['suite'], r['task_id']): r for r in texts['tasks']}
        model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
        model = model.cuda().requires_grad_(False).eval()
        normalizer = payload['normalizer']
        max_ticks = 40 if args.smoke else MAX_TICKS[suite]
        settings = {'policy': str(policy), 'policy_sha256': sha(policy), 'run_info': payload['run'], 'update': payload['update'], 'curve_point': bool(step), 'encoder': encoder,
                    'suite': suite, 'max_ticks': max_ticks, 'settle_ticks': SETTLE, 'execute_per_sample': EXECUTE,
                    'parallel': args.parallel, 'smoke': args.smoke, 'eval_texts_sha256': sha(HERE / 'eval_texts.json'),
                    'mujoco_gl': os.environ['MUJOCO_GL']}
        old = out / 'evaluation_settings.json'
        if old.exists():
            prev = read(old)
            for k in ('policy_sha256', 'max_ticks', 'eval_texts_sha256', 'smoke'):
                if prev[k] != settings[k]:
                    raise ValueError('输出文件夹里已有不同设置的评测结果，不混在一起: %s %s' % (out, k))
        write(old, settings)
        # 原指令的文字编码必须和训练时完全一致（检查文字编码器和 token）
        for t in tasks_meta:
            r = rows[(suite, t['task_id'])]
            if r['texts'][0] != t['instruction'] or r['texts'][1:] != t['test_paraphrases'] or r['bddl'] != t['bddl']:
                raise ValueError('评测指令和训练包不一致: %s/%d' % (suite, t['task_id']))
            row = r['text_rows'][0]; n = int(amask[row].sum()); m = int(payload['attention_mask'][t['task_id']].sum())
            diff = (all_language[row, :n].cpu() - payload['language'][t['task_id'], :m]).abs().max().item() if n == m else float('inf')
            if diff > 1e-3:
                raise ValueError('原指令的文字编码和训练时不同（差 %.2g）: %s' % (diff, t['instruction']))
        for t in tasks_meta:
            tid = t['task_id']
            if args.tasks and tid not in args.tasks:
                continue
            task_file = out / ('task_%d.json' % tid)
            if task_file.exists():
                print('SKIP', name, 'task', tid, '(done)', flush=True); continue
            if time.monotonic() - started > args.max_seconds or STOP['flag']:
                print('STOPPED (time limit) before', name, 'task', tid, flush=True)
                summarize_run(out, name, tasks_meta, settings); return 3
            r = rows[(suite, tid)]
            bddl = base / t['bddl']; init_file = base / t['init_states']
            if sha(bddl) != t['bddl_sha256'] or sha(init_file) != t['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + t['task'])
            init_states = np.asarray(torch.load(init_file, weights_only=False))
            plan = episode_plan(suite, tid, args.smoke, bool(step))
            lang = all_language[r['text_rows']]; lmask = amask[r['text_rows']]
            envs = []
            for _ in range(min(args.parallel, len(plan))):
                try:
                    envs.append(OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                                   ignore_done=True, horizon=max_ticks + SETTLE + 50, control_freq=20))
                except Exception as e:   # 内存不够时少开几个环境，结果不受影响（随机数和并行方式无关）
                    if not envs:
                        raise
                    print('only %d environments (%s)' % (len(envs), str(e)[:80]), flush=True); break
            pending = collections.deque(plan); free = list(envs); active = []; results = []
            t_task = time.monotonic()

            def start(env, ep):
                env.seed(ep['seed']); env.reset()
                obs = env.set_init_state(init_states[ep['init_state']])
                for _ in range(SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, OPEN], dtype=np.float32))
                gif = ep['kind'] == 'original' and ep['init_state'] < args.gifs_per_task
                return {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [],
                        'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0,
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if gif else None}
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                text_idx = torch.tensor([s['ep']['text'] for s in active], device='cuda')
                noise = torch.stack([episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    context = model.context(visual, lang[text_idx], lmask[text_idx],
                                            torch.from_numpy(proprio_features(proprio, normalizer)).cuda())
                    commands = decode_actions(sample_with_noise(model, context, noise).cpu().numpy(), normalizer)
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(EXECUTE, max_ticks - s['ticks'])]:
                        before = s['obs']['robot0_eef_pos']
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before))
                        if s['env'].check_success():
                            s['success'] = True; break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if s['success'] or s['ticks'] >= max_ticks:
                        signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                        ep = dict(s['ep'], instruction=r['texts'][s['ep']['text']], success=bool(s['success']), ticks=s['ticks'],
                                  calls=s['calls'], gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                  eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'])
                        results.append(ep); free.append(s['env'])
                        if s['frames'] is not None:
                            s['frames'][0].save(out / ('task%d_state%d_%s.gif' % (tid, ep['init_state'], 'ok' if ep['success'] else 'fail')),
                                                save_all=True, append_images=s['frames'][1:], duration=200, loop=0)
                    else:
                        still.append(s)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            orig = [e for e in results if e['kind'] == 'original']; par = [e for e in results if e['kind'] == 'paraphrase']
            write(task_file, {'task_id': tid, 'task': t['task'], 'suite': suite, 'texts': r['texts'], 'episodes': results,
                              'environments': len(envs), 'seconds': time.monotonic() - t_task,
                              'env_ticks': sum(e['ticks'] for e in results)})
            print('TASK_DONE %s task %d  original %d/%d  paraphrase %d/%d  %.0f s  %d envs  %.4f s/tick' % (
                name, tid, sum(e['success'] for e in orig), len(orig), sum(e['success'] for e in par), len(par),
                time.monotonic() - t_task, len(envs), (time.monotonic() - t_task) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize_run(out, name, tasks_meta, settings)
        print('RUN_DONE %s  original %s  paraphrase %s  (%d/%d tasks)' % (
            name, '%.1f%%' % (100 * s['original_rate']) if s['original_rate'] is not None else '-',
            '%.1f%%' % (100 * s['paraphrase_rate']) if s['paraphrase_rate'] is not None else '-', s['tasks_done'], len(tasks_meta)), flush=True)
        del model; torch.cuda.empty_cache()
    print('EVAL JOB DONE  %.0f s' % (time.monotonic() - started), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
