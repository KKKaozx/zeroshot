"""两种非指令评测 + 适配器输出（2026-12-23）：补充 libero_empty_default_v1。只评测，不训练。

1. 回合："do something" 和 "xxx"，每个模型 10 个场景 x 初始状态 0..9 x 2 句 = 200 个回合。
   设置、随机种子、扩散噪声、记录的内容都和空指令评测相同（同一个程序改出来的）。
2. 不跑回合的部分（outputs_<场景>.npz），用回合开始时的第一帧：
   a) 状态 0..24，18 句：空指令、do something、xxx、十条原指令、本任务的 5 条测试换说法；
      gram  = 适配器输出两两内积 [状态, 18, 18]；chunk = 第一段动作 [状态, 18, 16, 7]
   b) 状态 0..4，本任务的全部 LIBERO-Para 换说法；
      dots  = 适配器输出和前 13 句（三种非指令 + 十条原指令）的内积 [句子, 状态, 13]；norm2 = 自己的内积；para_chunk = 第一段动作
   适配器输出不含本体状态那一项（它对同一帧的所有句子都相同）。有了内积，任何距离和余弦都能算出来，不用下载原始向量。
第一帧只渲染一次，存在 _frames/，所有模型共用；每个回合开始时核对是不是同一帧（frame_diff）。
每个场景的结果单独存，中断后重跑会跳过已完成的场景。

本机小测：--runs-root <模型文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 --tasks 3 --smoke
集群：由 job.sh 调用。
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

STATES = list(range(10))
FRAME_STATES = list(range(25))
PARA_STATES = 5
NON = ['', 'do something', 'xxx']
RULE = 'do something and xxx on states 0-9; every episode runs all ticks; adapter outputs on states 0-24'
MOVABLE = ['akita_black_bowl_1', 'cream_cheese_1', 'wine_bottle_1', 'plate_1']
FIXTURES = [('wooden_cabinet_1', .02), ('flat_stove_1', .1)]
STOP = {'flag': False}


def episode_plan(suite, task_id, smoke):
    g = four.SUITES.index(suite) * 10 + task_id
    pairs = [(t, i) for t in NON[1:] for i in ([0, 5] if smoke else STATES)]
    return [{'kind': t, 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, (t, i) in enumerate(pairs)]


def joints(inner, name):
    return [float(inner.sim.data.get_joint_qpos(j)) for j in inner.get_object(name).joints]


def summarize_run(out, name, tasks_meta, settings):
    done = [four.read(out / ('task_%d.json' % t['task_id'])) for t in tasks_meta if (out / ('task_%d.json' % t['task_id'])).exists()]
    eps = [e for d in done for e in d['episodes']]
    earliest = {t: collections.Counter() for t in NON[1:]}; moved = {t: collections.Counter() for t in NON[1:]}
    for e in eps:
        g = [(v, int(k)) for k, v in e['first_tick'].items() if v > 0]; earliest[e['kind']][str(min(g)[1]) if g else 'none'] += 1
        m = [(v, k) for k, v in e['first_moved_tick'].items()]; moved[e['kind']][min(m)[1] if m else 'nothing'] += 1
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta), episodes=len(eps),
             first_completed_task={t: dict(c.most_common()) for t, c in earliest.items()}, first_moved={t: dict(c.most_common()) for t, c in moved.items()},
             max_frame_diff=max((d['max_frame_diff'] for d in done), default=None))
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
    ap.add_argument('--smoke', action='store_true', help='每任务 3 个回合，最多 40 步')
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
    para = four.read(HERE / 'para_ids.json'); non = [para['non_instructions'][t] for t in NON]
    width = len(texts['input_ids'][0]); N0 = len(texts['input_ids'])   # 三种非指令放在最后三行
    pad = lambda q, w: (q + [49407] * (w - len(q)), [1] * len(q) + [0] * (w - len(q)))
    amask = torch.tensor(texts['attention_mask'] + [pad(q, width)[1] for q in non], device='cuda')
    ids = torch.tensor(texts['input_ids'] + [pad(q, width)[0] for q in non], device='cuda')
    pw = max(len(p['ids']) for p in para['paraphrases']); pids = torch.tensor([pad(p['ids'], pw)[0] for p in para['paraphrases']]); pmask = torch.tensor([pad(p['ids'], pw)[1] for p in para['paraphrases']])
    with torch.no_grad():
        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()
        para_language = torch.cat([text_model(input_ids=pids[i:i + 256].cuda(), attention_mask=pmask[i:i + 256].cuda()).last_hidden_state.float().cpu() for i in range(0, len(pids), 256)])
    del text_model, weights; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    rows = {(r['suite'], r['task_id']): r for r in texts['tasks']}
    goals_of = lambda r: BDDLUtils.robosuite_parse_problem(str(base / r['bddl']))['goal_state']
    print('EVAL two non-instructions', args.names, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for name in args.names:
        out = args.output_root / name; out.mkdir(exist_ok=True)
        policy = args.runs_root / name / 'policy_final.pt'; report = args.runs_root / name / 'report.json'
        if not policy.is_file() or not report.is_file() or not four.read(report).get('execution_complete'):
            raise FileNotFoundError('模型还没训练完成: ' + str(policy))
        payload = torch.load(policy, map_location='cpu', weights_only=False)
        if payload.get('format') != 'libero-four-conditions-policy-v1' or payload['run']['name'] != name:
            raise ValueError('不是四条件训练的 policy 文件: ' + str(policy))
        suite = payload['run']['suite']; tasks_meta = payload['tasks']
        if suite != 'libero_goal':
            raise ValueError('这个评测只用于 LIBERO-Goal: ' + name)
        ref_rows = [N0, N0 + 1, N0 + 2] + [rows[(suite, k)]['text_rows'][0] for k in range(10)]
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

        def offline(tid, fimg, fpro, fstates, seed_of, out):
            own = rows[(suite, tid)]['text_rows'][1:]; mine = [i for i, p in enumerate(para['paraphrases']) if p['task_id'] == tid]; mine = mine[:64] if args.smoke else mine
            got = {'gram': [], 'chunk': [], 'dots': [], 'norm2': [], 'para_chunk': []}
            with torch.inference_mode():
                for j, st in enumerate(fstates):
                    v = vision(pixel_values=prepare_pixels(fimg[j:j + 1]).cuda()).last_hidden_state.half().float(); q = torch.from_numpy(proprio_features(fpro[j:j + 1], normalizer)).cuda(); z = four.episode_noise(seed_of(st), 0)[None].cuda()

                    def run(lang, mask):
                        A, C = [], []
                        for i in range(0, len(lang), 128):
                            a = model.adapter(v.expand(len(lang[i:i + 128]), -1, -1), lang[i:i + 128].cuda(), mask[i:i + 128].cuda()); A.append(a.double())
                            C.append(four.sample_with_noise(model, a + model.state_projection(q), z.expand(len(a), -1, -1, -1)).cpu().numpy())
                        return torch.cat(A), np.concatenate(C)
                    a, c = run(all_language[ref_rows + own], amask[ref_rows + own]); got['gram'].append((a @ a.T).cpu().numpy()); got['chunk'].append(c)
                    if st < PARA_STATES:
                        b, c = run(para_language[mine], pmask[mine]); got['dots'].append((b @ a[:13].T).cpu().numpy()); got['norm2'].append((b * b).sum(1).cpu().numpy()); got['para_chunk'].append(c.astype(np.float16))
            np.savez_compressed(out / ('outputs_%d.npz' % tid), states=np.array(fstates), para_index=np.array(mine), gram=np.stack(got['gram']), chunk=np.stack(got['chunk']).astype(np.float32),
                                dots=np.stack(got['dots'], 1), norm2=np.stack(got['norm2'], 1), para_chunk=np.stack(got['para_chunk'], 1))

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
            envs = []
            for _ in range(min(args.parallel, len(plan))):
                try:
                    envs.append(OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                                   ignore_done=True, horizon=max_ticks + four.SETTLE + 50, control_freq=20))
                except Exception as e:   # 内存不够时少开几个环境
                    if not envs:
                        raise
                    print('only %d environments (%s)' % (len(envs), str(e)[:80]), flush=True); break
            watch = {str(k): goals_of(rows[(suite, k)]) for k in range(10)}; own = str(tid)
            known = set(envs[0].env.object_states_dict)
            if any(x not in known for g in watch.values() for st in g for x in st[1:]):
                raise ValueError('要记录的目标条件里有场景中不存在的物体: %s' % watch)
            frame_diff = [0]
            pending = collections.deque(plan); free = list(envs); active = []; results = []; mismatches = 0; t0 = time.monotonic()

            def holds(env):
                return [w for w, g in watch.items() if all(env.env._eval_predicate(st) for st in g)]

            def layout(env):
                i = env.env; p = {m: i.sim.data.body_xpos[i.obj_body_id[m]].copy() for m in MOVABLE}
                return p, {f: joints(i, f) for f, _ in FIXTURES}

            def note_moves(s):
                p, f = layout(s['env'])
                for m in MOVABLE:
                    if np.linalg.norm(p[m] - s['pos0'][m]) > .03:
                        s['moved'].setdefault(m, s['ticks'])
                for (name_, limit) in FIXTURES:
                    for k, (a, b) in enumerate(zip(f[name_], s['fix0'][name_])):
                        if abs(a - b) > limit:
                            s['moved'].setdefault('%s:%d' % (name_, k), s['ticks'])

            def settle(env, seed, state):
                env.seed(seed); env.reset(); obs = env.set_init_state(init_states[state])
                for _ in range(four.SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))
                return obs

            fstates = [0, 1, 5] if args.smoke else FRAME_STATES; seed_of = lambda i: four.SEED_BASE + 1000 * (four.SUITES.index(suite) * 10 + tid) + i
            ff = args.output_root / '_frames' / ('scene_%d%s.npz' % (tid, '_smoke' if args.smoke else '')); ff.parent.mkdir(exist_ok=True)
            if not ff.exists():   # 第一帧和模型无关，只渲染一次
                shots = [settle(envs[0], seed_of(i), i) for i in fstates]; tmp = ff.with_name('%s.%d.tmp.npz' % (ff.stem, os.getpid()))
                np.savez_compressed(tmp, states=np.array(fstates), images=np.stack([o['agentview_image'] for o in shots]), proprio=np.stack([np.concatenate((o['robot0_joint_pos'], o['robot0_gripper_qpos'])) for o in shots]))
                os.replace(tmp, ff)
            with np.load(ff) as z:
                fimg, fpro = z['images'], z['proprio']; assert z['states'].tolist() == fstates
            offline(tid, fimg, fpro, fstates, seed_of, out)

            def start(env, ep):
                obs = settle(env, ep['seed'], ep['init_state'])
                frame_diff[0] = max(frame_diff[0], int(np.abs(obs['agentview_image'].astype(int) - fimg[fstates.index(ep['init_state'])].astype(int)).max()))
                gif = ep['init_state'] == 0; pos0, fix0 = layout(env)
                return {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [],
                        'first': {w: 0 for w in holds(env)}, 'now': [], 'pos0': pos0, 'fix0': fix0, 'moved': {}, 'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0,
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if gif else None}
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                noise = torch.stack([four.episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    state = torch.from_numpy(proprio_features(proprio, normalizer)).cuda(); n = len(active)
                    context = model.context(visual, all_language[[N0 + NON.index(s['ep']['kind']) for s in active]], amask[[N0 + NON.index(s['ep']['kind']) for s in active]], state)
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
                        note_moves(s)
                        now = bool(s['env'].check_success()); mismatches += now != (own in s['now']); s['success'] |= now
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if s['ticks'] < max_ticks:
                        still.append(s); continue
                    signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                    results.append(dict(s['ep'], instruction=s['ep']['kind'], success=s['success'], ticks=s['ticks'], calls=s['calls'],
                                        gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                        eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'],
                                        first_tick=s['first'], true_at_end=s['now'], first_moved_tick=s['moved']))
                    free.append(s['env'])
                    if s['frames'] is not None:
                        s['frames'][0].save(out / ('task%d_%s_state0.gif' % (tid, s['ep']['kind'].replace(' ', '_'))),
                                            save_all=True, append_images=s['frames'][1:], duration=200, loop=0)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            four.write(task_file, {'task_id': tid, 'task': t['task'], 'suite': suite, 'own': own, 'watched': watch,
                                   'goal_check_mismatches': int(mismatches), 'max_frame_diff': frame_diff[0], 'episodes': results, 'environments': len(envs),
                                   'seconds': time.monotonic() - t0, 'env_ticks': sum(e['ticks'] for e in results)})
            any_ = sum(any(v > 0 for v in e['first_tick'].values()) for e in results)
            print('TASK_DONE %s scene %d  completed any task %d/%d  %.0f s  %d envs  %.4f s/tick' % (name, tid, any_, len(results),
                time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize_run(out, name, tasks_meta, settings)
        print('RUN_DONE %s  first completed task %s  first moved %s  (%d/%d scenes)' % (name, s['first_completed_task'], s['first_moved'], s['tasks_done'], len(tasks_meta)), flush=True)
        del model; torch.cuda.empty_cache()
    print('EVAL DONE  %.0f s' % (time.monotonic() - started), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
