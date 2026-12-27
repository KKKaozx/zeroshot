"""语言依赖度评测（2026-12-16）：同一个模型、同样的初始状态和随机数，只把指令换成"错指令"或"空指令"。

方案：docs/LANGUAGE_RELIANCE_PLAN_20261216.md
  - 错指令：任务 k 收到同套件任务 (k+1) mod 10 的原指令（事先固定）；
  - 空指令：空字符串 ""（CLIP 只有开始和结束两个 token）；
  - 每种模式用官方初始状态 0..49，每个任务 50 个回合；成功仍按"本任务"判定。
回合的随机种子和扩散噪声与四条件评测的"原指令"回合完全相同（直接调用 evaluate_four_conditions.py 的函数），
所以可以和已有的原指令结果逐回合配对。步数上限、落稳步数、每次执行 4 步都一样。
在 LIBERO-Goal 上（十个任务场景相同），错指令回合还会检查"被要求的那个任务"有没有完成（instructed_task_done），
只记录，不提前结束回合。

每个模型每个任务的结果存 <输出>/<运行名>/task_<id>.json，中断后重跑跳过已完成的任务。

  集群：由 job.sh 调用（--group K）
  本机小测：training_cache/libero_native_env_v1/Scripts/python.exe -X utf8 deployment/libero_language_reliance_v1/evaluate_language_reliance.py \
      --runs-root <放 policy 的文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 --tasks 0 --smoke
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
import evaluate_four_conditions as four  # noqa: E402  只用它的函数和常数，不运行它的 main

MODES = ['wrong', 'empty']
EPISODES = 50
EMPTY_IDS = [49406, 49407]   # CLIP: 开始 token + 结束 token；其余用 49407 填充、mask 为 0（和 eval_texts.json 的填充方式一致）
STOP = {'flag': False}


def plan_for(suite, task_id, smoke):
    """seed 只由套件、任务、初始状态决定，和原指令回合完全相同。"""
    g = four.SUITES.index(suite) * 10 + task_id
    eps = []
    for mode in MODES:
        for s in range(2 if smoke else EPISODES):
            eps.append({'kind': mode, 'init_state': s, 'seed': four.SEED_BASE + 1000 * g + s})
    for i, ep in enumerate(eps):
        ep['episode'] = i
    return eps


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def summarize_run(out, name, tasks_meta, settings):
    done = [four.read(out / ('task_%d.json' % t['task_id'])) for t in tasks_meta if (out / ('task_%d.json' % t['task_id'])).exists()]
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta))
    for mode in MODES:
        eps = [e for d in done for e in d['episodes'] if e['kind'] == mode]
        s[mode + '_successes'] = sum(e['success'] for e in eps); s[mode + '_trials'] = len(eps)
        s[mode + '_rate'] = s[mode + '_successes'] / len(eps) if eps else None
    inst = [e['instructed_task_done'] for d in done for e in d['episodes'] if e.get('instructed_task_done') is not None]
    s['wrong_instructed_task_done'] = sum(inst) if inst else None; s['wrong_instructed_task_trials'] = len(inst)
    s['per_task'] = [{'task_id': d['task_id'], 'task': d['task'], 'wrong_instruction': d['wrong_instruction'],
                      **{m: '%d/%d' % (sum(e['success'] for e in d['episodes'] if e['kind'] == m),
                                       sum(1 for e in d['episodes'] if e['kind'] == m)) for m in MODES},
                      'wrong_instructed_task_done': sum(bool(e.get('instructed_task_done')) for e in d['episodes'] if e['kind'] == 'wrong')
                      if d['suite'] == 'libero_goal' else None} for d in done]
    four.write(out / 'summary.json', s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, required=True, help='<runs-root>/<运行名>/policy_final.pt')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--group', type=int, help='groups.json 里的第几组（集群用）'); ap.add_argument('--names', nargs='*')
    ap.add_argument('--libero-root', type=Path); ap.add_argument('--dino-assets', type=Path); ap.add_argument('--clip-assets', type=Path)
    ap.add_argument('--parallel', type=int, default=20)
    ap.add_argument('--tasks', type=int, nargs='*', help='只评测这些任务（调试用）')
    ap.add_argument('--max-seconds', type=float, default=10 * 3600, help='超过就不再开始新任务')
    ap.add_argument('--smoke', action='store_true', help='每任务每种模式 2 个回合，最多 40 步')
    ap.add_argument('--check-only', action='store_true', help='只检查文件和冻结编码器（CPU，不仿真）')
    args = ap.parse_args()
    started = time.monotonic()
    signal.signal(signal.SIGUSR1 if hasattr(signal, 'SIGUSR1') else signal.SIGTERM, lambda *_: STOP.update(flag=True))
    proto = four.read(HERE / 'protocol.json')
    local = os.name == 'nt'
    if local:
        args.parallel = min(args.parallel, 2)   # 本机内存有限（2026-12-02 死机过），最多 2 个环境
    root_default = Path(proto['local_project']) if local else Path('/projects/Zeroshot')
    libero_root = (args.libero_root or (root_default / (proto['local_libero_root'] if local else 'libero_runtime_v1'))).resolve()
    dino = args.dino_assets or Path(proto['local_dino_assets'] if local else '/projects/Zeroshot/' + proto['dino_assets'])
    clip = args.clip_assets or Path(proto['local_clip_assets'] if local else '/projects/Zeroshot/' + proto['clip_assets'])
    if args.group is not None:
        group = four.read(HERE / 'groups.json')['groups'][args.group]
        assert group['index'] == args.group
        names = group['names']
    else:
        names = args.names or []
    if not names:
        raise ValueError('需要 --group 或 --names')
    base = libero_root / 'libero/libero'
    for sub in ('bddl_files', 'init_files', 'assets'):
        if not (base / sub).is_dir():
            raise FileNotFoundError('LIBERO 文件夹不对: ' + str(base / sub))
    texts = four.read(HERE / 'eval_texts.json')
    if args.check_only:   # 登录节点 CPU 检查：不导入仿真，不用 GPU
        from frozen_encoders import check_assets
        for r in texts['tasks']:
            if four.sha(base / r['bddl']) != r['bddl_sha256'] or four.sha(base / r['init_states']) != r['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + r['task'])
        check_assets(dino, clip, proto['text_binding'])
        missing = []
        for g in four.read(HERE / 'groups.json')['groups']:
            for n in g['names']:
                p = args.runs_root / n
                if not (p / 'policy_final.pt').is_file() or not (p / 'report.json').is_file() or not four.read(p / 'report.json').get('execution_complete'):
                    missing.append(n)
        if missing:
            raise FileNotFoundError('这些模型找不到或没训练完: %s' % missing)
        import yaml, PIL, transformers  # noqa: F401
        print('CHECK OK: 18 policies found, BDDL and init states match, DINO/CLIP assets match', flush=True)
        return 0
    args.output_root = args.output_root.resolve(); args.output_root.mkdir(parents=True, exist_ok=True)
    cfg = args.output_root / '_libero_config'; cfg.mkdir(exist_ok=True)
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
    width = len(texts['input_ids'][0])
    ids_rows = texts['input_ids'] + [EMPTY_IDS + [49407] * (width - len(EMPTY_IDS))]
    mask_rows = texts['attention_mask'] + [[1] * len(EMPTY_IDS) + [0] * (width - len(EMPTY_IDS))]
    EMPTY_ROW = len(ids_rows) - 1
    weights = check_assets(dino, clip, proto['text_binding'])
    config = CLIPTextConfig.from_dict(four.read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text_model = restore_text(CLIPTextModel(config), weights).cuda().requires_grad_(False).eval()
    ids = torch.tensor(ids_rows, device='cuda'); amask = torch.tensor(mask_rows, device='cuda')
    with torch.no_grad():
        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()
    del text_model; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    print('EVAL language reliance', names, 'libero', libero_root, 'parallel', args.parallel, flush=True)
    for name in names:
        out = args.output_root / name; out.mkdir(exist_ok=True)
        policy = args.runs_root / name / 'policy_final.pt'; report = args.runs_root / name / 'report.json'
        if not policy.is_file() or not report.is_file() or not four.read(report).get('execution_complete'):
            raise FileNotFoundError('模型还没训练完成: ' + str(policy))
        payload = torch.load(policy, map_location='cpu', weights_only=False)
        if payload.get('format') != 'libero-four-conditions-policy-v1' or payload['run']['name'] != name:
            raise ValueError('不是四条件训练的 policy 文件: ' + str(policy))
        suite = payload['run']['suite']; tasks_meta = payload['tasks']
        rows = {(r['suite'], r['task_id']): r for r in texts['tasks']}
        model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
        model = model.cuda().requires_grad_(False).eval(); normalizer = payload['normalizer']
        max_ticks = 40 if args.smoke else four.MAX_TICKS[suite]
        settings = {'policy': str(policy), 'policy_sha256': four.sha(policy), 'run_info': payload['run'], 'update': payload['update'],
                    'suite': suite, 'modes': MODES, 'wrong_instruction_rule': 'task k gets the original instruction of task (k+1) mod 10 of the same suite',
                    'empty_input_ids': EMPTY_IDS, 'max_ticks': max_ticks, 'settle_ticks': four.SETTLE, 'execute_per_sample': four.EXECUTE,
                    'parallel': args.parallel, 'smoke': args.smoke, 'eval_texts_sha256': four.sha(HERE / 'eval_texts.json'),
                    'seed_rule': 'same as evaluate_four_conditions original episodes', 'mujoco_gl': os.environ['MUJOCO_GL']}
        old = out / 'evaluation_settings.json'
        if old.exists() and any(four.read(old)[k] != settings[k] for k in ('policy_sha256', 'max_ticks', 'eval_texts_sha256', 'smoke', 'modes')):
            raise ValueError('输出文件夹里已有不同设置的评测结果，不混在一起: %s' % out)
        four.write(old, settings)
        for t in tasks_meta:   # 原指令的文字编码必须和训练时完全一致
            r = rows[(suite, t['task_id'])]
            if r['texts'][0] != t['instruction'] or r['bddl'] != t['bddl']:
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
            r = rows[(suite, tid)]; donor = rows[(suite, (tid + 1) % 10)]
            bddl = base / t['bddl']; init_file = base / t['init_states']
            if four.sha(bddl) != t['bddl_sha256'] or four.sha(init_file) != t['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和训练时不同: ' + t['task'])
            init_states = np.asarray(torch.load(init_file, weights_only=False))
            text_row = {'wrong': donor['text_rows'][0], 'empty': EMPTY_ROW}
            given = {'wrong': donor['texts'][0], 'empty': ''}
            plan = plan_for(suite, tid, args.smoke)
            envs = []
            for _ in range(min(args.parallel, len(plan))):
                try:
                    envs.append(OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                                   ignore_done=True, horizon=max_ticks + four.SETTLE + 50, control_freq=20))
                except Exception as e:   # 内存不够时少开几个环境，结果不受影响
                    if not envs:
                        raise
                    print('only %d environments (%s)' % (len(envs), str(e)[:80]), flush=True); break
            donor_goal = None   # Goal：十个任务场景相同，可以在本场景里检查"被要求的任务"有没有完成
            if suite == 'libero_goal':
                donor_goal = BDDLUtils.robosuite_parse_problem(str(base / donor['bddl']))['goal_state']
                names_in_goal = {x for st in donor_goal for x in st[1:]}
                if not names_in_goal <= set(envs[0].env.object_states_dict):
                    raise ValueError('Goal 任务场景里缺少错指令任务的物体: %s' % (names_in_goal - set(envs[0].env.object_states_dict)))
            pending = collections.deque(plan); free = list(envs); active = []; results = []; t0 = time.monotonic()

            def start(env, ep):
                env.seed(ep['seed']); env.reset(); obs = env.set_init_state(init_states[ep['init_state']])
                for _ in range(four.SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))
                return {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'grip': [], 'inst_tick': None,
                        'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0,
                        'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if ep['init_state'] == 0 else None}
            while pending or active:
                while free and pending:
                    active.append(start(free.pop(), pending.popleft()))
                images = np.stack([s['obs']['agentview_image'] for s in active])
                proprio = np.stack([np.concatenate((s['obs']['robot0_joint_pos'], s['obs']['robot0_gripper_qpos'])) for s in active])
                idx = torch.tensor([text_row[s['ep']['kind']] for s in active], device='cuda')
                noise = torch.stack([four.episode_noise(s['ep']['seed'], s['calls']) for s in active]).cuda()
                with torch.inference_mode():
                    visual = vision(pixel_values=prepare_pixels(images).cuda()).last_hidden_state.half().float()
                    context = model.context(visual, all_language[idx], amask[idx], torch.from_numpy(proprio_features(proprio, normalizer)).cuda())
                    commands = decode_actions(four.sample_with_noise(model, context, noise).cpu().numpy(), normalizer)
                still = []
                for s, cmd in zip(active, commands):
                    s['calls'] += 1
                    for action in cmd[:min(four.EXECUTE, max_ticks - s['ticks'])]:
                        before = s['obs']['robot0_eef_pos']
                        s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1; s['grip'].append(float(action[6]))
                        s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before))
                        if donor_goal is not None and s['ep']['kind'] == 'wrong' and s['inst_tick'] is None \
                                and all(s['env'].env._eval_predicate(st) for st in donor_goal):
                            s['inst_tick'] = s['ticks']
                        if s['env'].check_success():
                            s['success'] = True; break
                    if s['frames'] is not None:
                        s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                    if not s['success'] and s['ticks'] < max_ticks:
                        still.append(s); continue
                    signs = np.sign(np.array(s['grip'])); signs = signs[signs != 0]
                    kind = s['ep']['kind']
                    results.append(dict(s['ep'], instruction=given[kind], success=bool(s['success']), ticks=s['ticks'], calls=s['calls'],
                                        gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                        eef_displacement=float(np.linalg.norm(s['obs']['robot0_eef_pos'] - s['eef0'])), eef_path=s['path'],
                                        instructed_task_done=(s['inst_tick'] is not None) if (donor_goal is not None and kind == 'wrong') else None,
                                        instructed_task_tick=s['inst_tick']))
                    free.append(s['env'])
                    if s['frames'] is not None:
                        s['frames'][0].save(out / ('task%d_state0_%s_%s.gif' % (tid, kind, 'ok' if s['success'] else 'fail')), save_all=True,
                                            append_images=s['frames'][1:], duration=200, loop=0)
                active = still
            for env in envs:
                env.close()
            results.sort(key=lambda e: e['episode'])
            four.write(task_file, {'task_id': tid, 'task': t['task'], 'suite': suite, 'original_instruction': r['texts'][0],
                                   'wrong_instruction': donor['texts'][0], 'wrong_instruction_task_id': donor['task_id'],
                                   'episodes': results, 'environments': len(envs), 'seconds': time.monotonic() - t0,
                                   'env_ticks': sum(e['ticks'] for e in results)})
            msg = '  '.join('%s %d/%d' % (m, sum(e['success'] for e in results if e['kind'] == m), sum(1 for e in results if e['kind'] == m)) for m in MODES)
            if donor_goal is not None:
                msg += '  instructed-task %d' % sum(bool(e['instructed_task_done']) for e in results if e['kind'] == 'wrong')
            print('TASK_DONE %s task %d  %s  %.0f s  %d envs  %.4f s/tick' % (
                name, tid, msg, time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
        s = summarize_run(out, name, tasks_meta, settings)
        print('RUN_DONE %s  wrong %s  empty %s  (%d/%d tasks)' % (name, s['wrong_rate'], s['empty_rate'], s['tasks_done'], len(tasks_meta)), flush=True)
        del model; torch.cuda.empty_cache()
    print('EVAL JOB DONE  %.0f s' % (time.monotonic() - started), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
