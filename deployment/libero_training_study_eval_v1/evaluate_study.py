"""训练研究的评测（2026-12-26）：措辞研究和碗条件。只评测，不训练。方案：docs/TRAINING_STUDY_PROTOCOL_20261225_en.md 和 docs/TRAINING_STUDY_NOTE_20261226_zh.md。

由词组实验的 evaluate_phrases.py 改成。回合表在 study_sentences.json：
  措辞研究的模型：120 句 x 10 或 20 个初始状态（从 25 开始），每个模型 1,380 个回合；自己的任务成功或满 300 步时结束。
  碗少、炉子多和旧的不增强模型：空指令 10 个场景 x 状态 0..49（跑满 300 步，和以前的空指令评测一样）+ 原指令 x 状态 0..9，共 600 个回合。
随机种子只由任务和初始状态决定，所有句子、所有模型相同。除了原来的记录，另存 hand48：手在开始时和前 48 步每一步的位置（米）。
每个任务的结果单独存，中断后重跑会跳过已完成的任务。日志和进度表不显示任何结果。

本机小测：--names libero_goal_none_s42 --tasks 3 --smoke；集群：由 job.sh 调用。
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

RULE = 'training study: see study_sentences.json'
HAND_STEPS = 48
MOVABLE = ['akita_black_bowl_1', 'cream_cheese_1', 'wine_bottle_1', 'plate_1']
FIXTURES = [('wooden_cabinet_1', .02), ('flat_stove_1', .1)]
STOP = {'flag': False}


def arm_of(condition):
    return 'bowl' if condition in ('none', 'bowl_less', 'stove_more') else 'wording'


def model_folder(root, name):
    """旧的不增强模型在 libero-4cond-v1，新模型在 libero-training-study-v1。"""
    return root / ('libero-4cond-v1' if name.startswith('libero_goal_none_') else 'libero-training-study-v1') / name


def episode_plan(suite, task_id, smoke, sentences):
    g = four.SUITES.index(suite) * 10 + task_id; mine = [q for q in sentences if q['task'] == task_id]
    if smoke:   # 每种句子只留一句、一个状态
        first = {}
        for q in mine: first.setdefault((q['part'], q['version']), q)
        mine = list(first.values())
    pairs = [(q, i) for q in mine for i in (q['states'][:1] if smoke else q['states'])]
    return [{'sentence': q['id'], 'part': q['part'], 'version': q['version'], 'opening': q['opening'], 'predicted': q['predicted'], 'full': q['full'],
             'instruction': q['text'], 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, (q, i) in enumerate(pairs)]


def joints(inner, name):
    return [float(inner.sim.data.get_joint_qpos(j)) for j in inner.get_object(name).joints]


def summarize_run(out, name, tasks_meta, settings):
    done = [four.read(out / ('task_%d.json' % t['task_id'])) for t in tasks_meta if (out / ('task_%d.json' % t['task_id'])).exists()]
    # 只写进度和完整性，不写任何结果：全部跑完之后再用事先固定的程序分析
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta), episodes=sum(len(d['episodes']) for d in done),
             goal_check_mismatches=sum(d['goal_check_mismatches'] for d in done), max_frame_diff=max((d['max_frame_diff'] for d in done), default=None))
    four.write(out / 'summary.json', s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-root', type=Path, required=True, help='放 libero-4cond-v1 和 libero-training-study-v1 的文件夹')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--names', nargs='*', default=[])
    ap.add_argument('--parallel', type=int, default=20)
    ap.add_argument('--tasks', type=int, nargs='*', help='只评测这些任务（调试用）')
    ap.add_argument('--max-seconds', type=float, default=10 * 3600, help='超过就不再开始新任务')
    ap.add_argument('--smoke', action='store_true', help='每个版本 1 个回合，最多 40 步')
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
        names = [n for g in four.read(HERE / 'groups.json')['groups'] if g['stage'] == 'stage1' for n in g['names']]
        ready = [n for n in names if (model_folder(args.runs_root, n) / 'policy_final.pt').is_file() and (model_folder(args.runs_root, n) / 'report.json').is_file()
                 and four.read(model_folder(args.runs_root, n) / 'report.json').get('execution_complete')]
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
    sentences = four.read(HERE / 'study_sentences.json')['sentences']; N0 = len(texts['input_ids']); row_of = {q['id']: N0 + k for k, q in enumerate(sentences)}
    width = max(len(texts['input_ids'][0]), max(len(q['ids']) for q in sentences))   # 填充 49407、mask 0，和 eval_texts.json 相同
    pad = lambda q, m: (q + [49407] * (width - len(q)), m + [0] * (width - len(m)))
    both = [pad(q, m) for q, m in zip(texts['input_ids'], texts['attention_mask'])] + [pad(q['ids'], [1] * len(q['ids'])) for q in sentences]
    ids = torch.tensor([b[0] for b in both]); amask = torch.tensor([b[1] for b in both], device='cuda')
    with torch.no_grad():
        all_language = torch.cat([text_model(input_ids=ids[k].cuda(), attention_mask=amask[k]).last_hidden_state.float() for k in (slice(0, N0), slice(N0, None))])   # 前 N0 行和旧评测同一批，编码逐位相同
    del text_model, weights; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    rows = {(r['suite'], r['task_id']): r for r in texts['tasks']}
    goals_of = lambda r: BDDLUtils.robosuite_parse_problem(str(base / r['bddl']))['goal_state']
    print('EVAL training study', args.names, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for name in args.names:
        out = args.output_root / name; out.mkdir(exist_ok=True)
        policy = model_folder(args.runs_root, name) / 'policy_final.pt'; report = policy.with_name('report.json')
        if not policy.is_file() or not report.is_file() or not four.read(report).get('execution_complete'):
            raise FileNotFoundError('模型还没训练完成: ' + str(policy))
        payload = torch.load(policy, map_location='cpu', weights_only=False)
        if payload.get('format') != 'libero-four-conditions-policy-v1' or payload['run']['name'] != name:
            raise ValueError('不是四条件训练的 policy 文件: ' + str(policy))
        suite = payload['run']['suite']; tasks_meta = payload['tasks']
        if suite != 'libero_goal':
            raise ValueError('这个评测只用于 LIBERO-Goal: ' + name)
        arm = arm_of(payload['run']['condition']); use_sentences = [q for q in sentences if q['arm'] == arm]; fstates = [25, 26, 27] if arm == 'wording' else [0, 1, 2]
        ref_rows = [rows[(suite, k)]['text_rows'][0] for k in range(10)]
        model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
        model = model.cuda().requires_grad_(False).eval(); normalizer = payload['normalizer']
        max_ticks = 40 if args.smoke else four.MAX_TICKS[suite]
        settings = {'policy': str(policy), 'policy_sha256': four.sha(policy), 'run_info': payload['run'], 'update': payload['update'],
                    'suite': suite, 'episode_rule': RULE, 'max_ticks': max_ticks, 'settle_ticks': four.SETTLE,
                    'execute_per_sample': four.EXECUTE, 'parallel': args.parallel, 'smoke': args.smoke,
                    'eval_texts_sha256': four.sha(HERE / 'eval_texts.json'), 'sentences_sha256': four.sha(HERE / 'study_sentences.json'), 'mujoco_gl': os.environ['MUJOCO_GL']}
        old = out / 'evaluation_settings.json'
        if old.exists() and any(four.read(old)[k] != settings[k] for k in ('policy_sha256', 'episode_rule', 'max_ticks', 'eval_texts_sha256', 'sentences_sha256', 'smoke')):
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
            mine = [q['id'] for q in use_sentences if q['task'] == tid]; use = ref_rows + [row_of[q] for q in mine]; got = {'gram': [], 'chunk': []}
            with torch.inference_mode():
                for j, st in enumerate(fstates):
                    v = vision(pixel_values=prepare_pixels(fimg[j:j + 1]).cuda()).last_hidden_state.half().float(); q = torch.from_numpy(proprio_features(fpro[j:j + 1], normalizer)).cuda(); z = four.episode_noise(seed_of(st), 0)[None].cuda()

                    def run(lang, mask):
                        A, C = [], []
                        for i in range(0, len(lang), 128):
                            a = model.adapter(v.expand(len(lang[i:i + 128]), -1, -1), lang[i:i + 128].cuda(), mask[i:i + 128].cuda()); A.append(a.double())
                            C.append(four.sample_with_noise(model, a + model.state_projection(q), z.expand(len(a), -1, -1, -1)).cpu().numpy())
                        return torch.cat(A), np.concatenate(C)
                    a, c = run(all_language[use], amask[use]); got['gram'].append((a @ a.T).cpu().numpy()); got['chunk'].append(c)
            np.savez_compressed(out / ('outputs_%d.npz' % tid), states=np.array(fstates), sentence=np.array(mine), gram=np.stack(got['gram']), chunk=np.stack(got['chunk']).astype(np.float32))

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
            plan = episode_plan(suite, tid, args.smoke, use_sentences)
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

            seed_of = lambda i: four.SEED_BASE + 1000 * (four.SUITES.index(suite) * 10 + tid) + i
            ff = args.output_root / '_frames' / ('%s_scene_%d%s.npz' % (arm, tid, '_smoke' if args.smoke else '')); ff.parent.mkdir(exist_ok=True)
            if not ff.exists():   # 第一帧和模型无关，只渲染一次
                shots = [settle(envs[0], seed_of(i), i) for i in fstates]; tmp = ff.with_name('%s.%d.tmp.npz' % (ff.stem, os.getpid()))
                np.savez_compressed(tmp, states=np.array(fstates), images=np.stack([o['agentview_image'] for o in shots]), proprio=np.stack([np.concatenate((o['robot0_joint_pos'], o['robot0_gripper_qpos'])) for o in shots]))
                os.replace(tmp, ff)
            with np.load(ff) as z:
                fimg, fpro = z['images'], z['proprio']; assert z['states'].tolist() == fstates
            offline(tid, fimg, fpro, fstates, seed_of, out)

            def start(env, ep):
                obs = settle(env, ep['seed'], ep['init_state'])
                if ep['init_state'] in fstates:
                    frame_diff[0] = max(frame_diff[0], int(np.abs(obs['agentview_image'].astype(int) - fimg[fstates.index(ep['init_state'])].astype(int)).max()))
                gif = False; pos0, fix0 = layout(env)
                return {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [],
                        'first': {w: 0 for w in holds(env)}, 'now': [], 'pos0': pos0, 'fix0': fix0, 'moved': {}, 'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0, 'hand': [obs['robot0_eef_pos'].copy()],
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if gif else None}
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                noise = torch.stack([four.episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    state = torch.from_numpy(proprio_features(proprio, normalizer)).cuda()
                    context = model.context(visual, all_language[[row_of[s['ep']['sentence']] for s in active]], amask[[row_of[s['ep']['sentence']] for s in active]], state)
                    commands = decode_actions(four.sample_with_noise(model, context, noise).cpu().numpy(), normalizer)
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(four.EXECUTE, max_ticks - s['ticks'])]:
                        before = s['obs']['robot0_eef_pos']
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before))
                        if len(s['hand']) <= HAND_STEPS:
                            s['hand'].append(s['obs']['robot0_eef_pos'].copy())
                        s['now'] = holds(s['env'])
                        for w in s['now']:
                            s['first'].setdefault(w, s['ticks'])
                        note_moves(s)
                        s['success'] = bool(s['env'].check_success()); mismatches += s['success'] != (own in s['now'])
                        if s['success'] and not s['ep']['full']:
                            break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if (s['ep']['full'] or not s['success']) and s['ticks'] < max_ticks:
                        still.append(s); continue
                    signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                    results.append(dict(s['ep'], success=s['first'].get(own, 0) > 0 or s['success'], ticks=s['ticks'], calls=s['calls'],
                                        gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                        eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'],
                                        first_tick=s['first'], true_at_end=s['now'], first_moved_tick=s['moved'], hand48=np.round(np.array(s['hand']), 4).tolist()))
                    free.append(s['env'])
                    if s['frames'] is not None:
                        s['frames'][0].save(out / ('sentence%d_%s.gif' % (s['ep']['sentence'], 'ok' if s['success'] else 'fail')),
                                            save_all=True, append_images=s['frames'][1:], duration=200, loop=0)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            four.write(task_file, {'task_id': tid, 'task': t['task'], 'suite': suite, 'own': own, 'watched': watch,
                                   'goal_check_mismatches': int(mismatches), 'max_frame_diff': frame_diff[0], 'episodes': results, 'environments': len(envs),
                                   'seconds': time.monotonic() - t0, 'env_ticks': sum(e['ticks'] for e in results)})
            print('TASK_DONE %s task %d  %d episodes  %.0f s  %d envs  %.4f s/tick' % (name, tid, len(results),
                time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize_run(out, name, tasks_meta, settings)
        print('RUN_DONE %s  %d episodes  (%d/%d tasks)' % (name, s['episodes'], s['tasks_done'], len(tasks_meta)), flush=True)
        del model; torch.cuda.empty_cache()
    print('EVAL DONE  %.0f s' % (time.monotonic() - started), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
