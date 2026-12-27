"""VLA-Adapter 官方 LIBERO 模型的语言依赖度评测（2026-12-16，方案 docs/LANGUAGE_RELIANCE_PLAN_20261216.md）。

由 evaluate_vla_adapter.py 改出，模型输入、动作处理、环境设置完全相同，只改指令：
  - 错指令：任务 k 收到同套件任务 (k+1) mod 10 的原指令；空指令：空字符串；
  - 每种模式用官方初始状态 0..49，成功仍按本任务判定，可和已有原指令结果（reports/vla_adapter_eval_local）逐回合配对；
  - LIBERO-Goal 上错指令回合另外记录"被要求的任务"有没有完成（instructed_task_done），不提前结束回合。

以下是原评测脚本的说明（原指令/换说法部分在本脚本中不再运行）：


每个任务 75 个回合，和 libero_four_conditions_eval_v1 完全相同：
  - 原指令 50 个回合：官方初始状态 0..49；
  - 5 条测试换说法各 5 个回合：第 k 条用初始状态 5k..5k+4。
指令文字取自 eval_texts.json（和四条件评测是同一个文件）。

模型的输入和动作处理全部调用 VLA-Adapter 自己的代码（experiments/robot/*），和它的 run_libero_eval.py 一致：
  - 远景 + 腕部相机，环境渲染 256×256，旋转 180°，JPEG 编解码后缩放到 224，中心裁剪；
  - 状态 = 末端位置 + 轴角 + 两指位置（8 维）；
  - 一次输出 8 步，全部执行后再观察；夹爪动作二值化并翻转符号；
  - 先执行 10 步"不动、夹爪张开"；最多 Spatial 220 / Object 280 / Goal 300 / LIBERO-10 520 步。
和官方脚本的两处不同（为了配对、可续跑）：
  - 每个回合开始前都 env.seed(0)，官方只在建环境时 seed(0) 一次；这样每个回合的结果和回合顺序无关；
  - 每步用 env.check_success() 判断成功（官方用 env.step 返回的 done，含义相同）。
模型输出是确定的（L1 回归，没有采样），所以同一初始状态上不同指令之间是严格配对的。

用法（在任意目录运行都可以）：
  python evaluate_vla_adapter.py --vla-root <VLA-Adapter 源码> --checkpoint <模型文件夹> --suite libero_spatial \
      --libero-root <LIBERO 源码> --output-root <输出文件夹> [--tasks 0 1] [--smoke]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
MAX_TICKS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
SETTLE = 10
ORIGINAL_EPISODES = 50
PARAPHRASES = 5
EPISODES_PER_PARAPHRASE = 5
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


MODES = ['wrong', 'empty']


def episode_plan(smoke, n=ORIGINAL_EPISODES):
    eps = []
    for mode in MODES:
        for s in range(2 if smoke else n):
            eps.append({'kind': mode, 'text': None, 'init_state': s})
    for i, ep in enumerate(eps):
        ep['episode'] = i
    return eps


def old_episode_plan(smoke):
    eps = []
    n_orig, n_par = (2, 1) if smoke else (ORIGINAL_EPISODES, EPISODES_PER_PARAPHRASE)
    for s in range(n_orig):
        eps.append({'kind': 'original', 'text': 0, 'init_state': s})
    for k in range(PARAPHRASES):
        for e in range(n_par):
            eps.append({'kind': 'paraphrase', 'text': 1 + k, 'init_state': EPISODES_PER_PARAPHRASE * k + e})
    for i, ep in enumerate(eps):
        ep['episode'] = i
    return eps


def summarize_run(out, name, task_ids, settings):
    done = [read(out / ('task_%d.json' % t)) for t in task_ids if (out / ('task_%d.json' % t)).exists()]
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(task_ids))
    for mode in MODES:
        eps = [e for d in done for e in d['episodes'] if e['kind'] == mode]
        s[mode + '_successes'] = sum(e['success'] for e in eps); s[mode + '_trials'] = len(eps)
        s[mode + '_rate'] = s[mode + '_successes'] / len(eps) if eps else None
    inst = [e['instructed_task_done'] for d in done for e in d['episodes'] if e.get('instructed_task_done') is not None]
    s['wrong_instructed_task_done'] = sum(inst) if inst else None; s['wrong_instructed_task_trials'] = len(inst)
    s['per_task'] = [{'task_id': d['task_id'], 'task': d['task'], 'wrong_instruction': d['wrong_instruction'],
                      **{m: '%d/%d' % (sum(e['success'] for e in d['episodes'] if e['kind'] == m),
                                       sum(1 for e in d['episodes'] if e['kind'] == m)) for m in MODES}} for d in done]
    write(out / 'summary.json', s)
    return s


def old_summarize_run(out, name, task_ids, settings):
    done = [read(out / ('task_%d.json' % t)) for t in task_ids if (out / ('task_%d.json' % t)).exists()]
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
    summary = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(task_ids),
                   original_successes=o, original_trials=on, original_rate=o / on if on else None,
                   paraphrase_successes=p, paraphrase_trials=pn, paraphrase_rate=p / pn if pn else None,
                   original_on_paraphrase_states_rate=q / qn if qn else None,
                   paraphrase_gap=(p / pn - q / qn) if pn and qn else None, per_task=per_task)
    write(out / 'summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vla-root', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--suite', choices=SUITES, required=True)
    ap.add_argument('--libero-root', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--name', default=None, help='输出子文件夹名，默认 vla_adapter_<模型文件夹名>')
    ap.add_argument('--tasks', type=int, nargs='*')
    ap.add_argument('--max-seconds', type=float, default=36000)
    ap.add_argument('--gifs-per-task', type=int, default=1)
    ap.add_argument('--episodes', type=int, default=ORIGINAL_EPISODES, help='每种模式的回合数（初始状态 0..n-1），正式评测用默认 50')
    ap.add_argument('--smoke', action='store_true', help='每个任务只跑 2 个原指令 + 5 个换说法回合，最多 40 步')
    ap.add_argument('--only-episodes', nargs='*', default=None, metavar='TEXT:STATE',
                    help='诊断用：只跑这些回合（文本编号:初始状态，0=原指令），每个回合都存动图。请配合单独的 --name 使用')
    args = ap.parse_args()
    only = {tuple(int(x) for x in s.split(':')) for s in args.only_episodes} if args.only_episodes else None
    if only and not args.name:
        raise ValueError('--only-episodes 必须配合单独的 --name，避免和正式结果混在一起')
    started = time.monotonic()
    signal.signal(signal.SIGUSR1 if hasattr(signal, 'SIGUSR1') else signal.SIGTERM, lambda *_: STOP.update(flag=True))

    vla_root = args.vla_root.resolve(); ckpt = args.checkpoint.resolve(); libero_root = args.libero_root.resolve()
    base = libero_root / 'libero' / 'libero'
    out_root = args.output_root.resolve(); out_root.mkdir(parents=True, exist_ok=True)
    name = args.name or ('vla_adapter_reliance_' + ckpt.name)
    if only is not None:
        raise ValueError('本脚本不支持 --only-episodes')
    out = out_root / name; out.mkdir(exist_ok=True)

    # LIBERO 的配置文件放在输出文件夹里（不写到用户主目录）
    cfg_dir = out_root / '_libero_config'; cfg_dir.mkdir(exist_ok=True)
    import yaml
    (cfg_dir / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'),
        'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'), 'datasets': str(cfg_dir)}), encoding='utf-8')
    local = os.name == 'nt'
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg_dir), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    os.environ.setdefault('MUJOCO_GL', 'glfw' if local else 'egl')
    if not local:
        os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    # VLA-Adapter 的代码用相对路径找 prismatic/，并按命令行里是否有 "libero" 选常数（这里一定有）
    os.chdir(vla_root)
    sys.path[:0] = [str(vla_root), str(libero_root)]

    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')   # TensorFlow 只用来做图片 JPEG 编解码和缩放，不占显卡
    import numpy as np
    import torch
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    import libero.libero.envs.bddl_utils as BDDLUtils
    from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
    from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, resize_image_for_policy
    from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model, invert_gripper_action, \
        normalize_gripper_action, set_seed_everywhere
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
    if NUM_ACTIONS_CHUNK != 8 or PROPRIO_DIM != 8:
        raise RuntimeError('VLA-Adapter 没有选到 LIBERO 的常数: chunk %d proprio %d' % (NUM_ACTIONS_CHUNK, PROPRIO_DIM))
    if not torch.cuda.is_available():
        raise RuntimeError('需要 GPU')

    class Cfg:   # run_libero_eval.GenerateConfig 里评测用到的字段，取官方默认值
        model_family = 'openvla'; pretrained_checkpoint = str(ckpt); use_l1_regression = True; use_minivlm = True
        num_diffusion_steps = 50; use_film = False; num_images_in_input = 2; use_proprio = True; center_crop = True
        num_open_loop_steps = 8; unnorm_key = ''; load_in_8bit = False; load_in_4bit = False
        task_suite_name = args.suite; save_version = 'vla-adapter'; use_pro_version = 'pro' in ckpt.name.lower()
    cfg = Cfg()
    set_seed_everywhere(7)
    model = get_model(cfg); model.set_version(cfg.save_version)
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    action_head = get_action_head(cfg, model.llm_dim)
    processor = get_processor(cfg)
    key = args.suite if args.suite in model.norm_stats else args.suite + '_no_noops'
    if key not in model.norm_stats:
        raise ValueError('模型里没有这个套件的动作归一化参数: %s（有 %s）' % (args.suite, list(model.norm_stats)))
    cfg.unnorm_key = key
    resize_size = get_image_resize_size(cfg)

    texts = read(HERE / 'eval_texts.json')
    rows = {r['task_id']: r for r in texts['tasks'] if r['suite'] == args.suite}
    task_ids = sorted(rows)
    max_ticks = 40 if args.smoke else MAX_TICKS[args.suite]
    settings = {'checkpoint': str(ckpt), 'model_safetensors_sha256': sha(ckpt / 'model.safetensors'),
                'action_head_sha256': sha(next(ckpt.glob('action_head--*.pt'))), 'use_pro_version': cfg.use_pro_version,
                'unnorm_key': key, 'suite': args.suite, 'max_ticks': max_ticks, 'settle_ticks': SETTLE,
                'execute_per_sample': cfg.num_open_loop_steps, 'env_image_resolution': 256, 'env_seed': 0,
                'smoke': args.smoke, 'modes': MODES, 'episodes_per_mode': args.episodes,
                'wrong_instruction_rule': 'task k gets the original instruction of task (k+1) mod 10 of the same suite', 'eval_texts_sha256': sha(HERE / 'eval_texts.json'), 'mujoco_gl': os.environ['MUJOCO_GL']}
    old = out / 'evaluation_settings.json'
    if old.exists():
        prev = read(old)
        for k in ('model_safetensors_sha256', 'max_ticks', 'eval_texts_sha256', 'smoke'):
            if prev[k] != settings[k]:
                raise ValueError('输出文件夹里已有不同设置的评测结果，不混在一起: %s %s' % (out, k))
    write(old, settings)
    print('EVAL', name, 'suite', args.suite, 'checkpoint', ckpt, 'pro', cfg.use_pro_version, flush=True)

    for tid in task_ids:
        if args.tasks and tid not in args.tasks:
            continue
        task_file = out / ('task_%d.json' % tid)
        if task_file.exists():
            print('SKIP', name, 'task', tid, '(done)', flush=True); continue
        if time.monotonic() - started > args.max_seconds or STOP['flag']:
            print('STOPPED (time limit) before task', tid, flush=True)
            summarize_run(out, name, task_ids, settings); return 3
        r = rows[tid]
        bddl = base / r['bddl']; init_file = base / r['init_states']
        if sha(bddl) != r['bddl_sha256'] or sha(init_file) != r['init_states_sha256']:
            raise ValueError('BDDL 或初始状态文件和四条件评测时不同: ' + r['task'])
        init_states = np.asarray(torch.load(init_file, weights_only=False))
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                                 ignore_done=True, horizon=max_ticks + SETTLE + 50)
        donor = rows[(tid + 1) % len(task_ids)]
        donor_goal = None
        if args.suite == 'libero_goal':   # 十个任务场景相同：检查被要求的（错的）任务有没有完成
            donor_goal = BDDLUtils.robosuite_parse_problem(str(base / donor['bddl']))['goal_state']
            need = {x for st in donor_goal for x in st[1:]}
            if not need <= set(env.env.object_states_dict):
                raise ValueError('Goal 场景里缺少错指令任务的物体: %s' % (need - set(env.env.object_states_dict)))
        results = []; t_task = time.monotonic(); ticks_total = 0
        for ep in episode_plan(args.smoke, args.episodes):
            if only is not None and (ep['text'], ep['init_state']) not in only:
                continue
            text = donor['texts'][0] if ep['kind'] == 'wrong' else ''
            inst_tick = None
            env.seed(0); env.reset()
            obs = env.set_init_state(init_states[ep['init_state']])
            for _ in range(SETTLE):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            gif = ep['init_state'] < args.gifs_per_task
            frames = [Image.fromarray(get_libero_image(obs).copy())] if gif else None
            eef0 = obs['robot0_eef_pos'].copy(); path = 0.0; ticks = 0; calls = 0; grip = []; success = False; error = None
            queue = []
            try:
                while ticks < max_ticks:
                    if not queue:
                        observation = {
                            'full_image': resize_image_for_policy(get_libero_image(obs), resize_size),
                            'wrist_image': resize_image_for_policy(get_libero_wrist_image(obs), resize_size),
                            'state': np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                                                     obs['robot0_gripper_qpos'])),
                        }
                        queue = list(get_action(cfg, model, observation, text, processor=processor, action_head=action_head,
                                                proprio_projector=proprio_projector, noisy_action_projector=None,
                                                use_film=False, use_minivlm=True))
                        calls += 1
                    action = invert_gripper_action(normalize_gripper_action(np.asarray(queue.pop(0)), binarize=True))
                    before = obs['robot0_eef_pos'].copy()
                    obs, _, _, _ = env.step(action.tolist()); ticks += 1; grip.append(float(action[6]))
                    path += float(np.linalg.norm(obs['robot0_eef_pos'] - before))
                    if donor_goal is not None and ep['kind'] == 'wrong' and inst_tick is None \
                            and all(env.env._eval_predicate(st) for st in donor_goal):
                        inst_tick = ticks
                    if frames is not None and ticks % 4 == 0:
                        frames.append(Image.fromarray(get_libero_image(obs).copy()))
                    if env.check_success():
                        success = True; break
            except Exception as e:   # 官方脚本也把出错的回合记为失败；这里另外记下错误
                error = repr(e)[:300]
                print('EPISODE ERROR task %d episode %d: %s' % (tid, ep['episode'], error), flush=True)
            signs = np.sign(np.array(grip)); signs = signs[signs != 0]
            results.append(dict(ep, instruction=text, success=bool(success), ticks=ticks, calls=calls,
                                gripper_switches=int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
                                eef_displacement=float(np.linalg.norm(obs['robot0_eef_pos'] - eef0)), eef_path=path, error=error,
                                instructed_task_done=(inst_tick is not None) if (donor_goal is not None and ep['kind'] == 'wrong') else None,
                                instructed_task_tick=inst_tick))
            ticks_total += ticks
            if frames is not None:
                frames[0].save(out / ('task%d_state%d_%s_%s.gif' % (tid, ep['init_state'], ep['kind'], 'ok' if success else 'fail')),
                               save_all=True, append_images=frames[1:], duration=200, loop=0)
        env.close()
        write(task_file, {'task_id': tid, 'task': r['task'], 'suite': args.suite, 'original_instruction': r['texts'][0],
                          'wrong_instruction': donor['texts'][0], 'wrong_instruction_task_id': donor['task_id'], 'episodes': results,
                          'environments': 1, 'seconds': time.monotonic() - t_task, 'env_ticks': ticks_total})
        msg = '  '.join('%s %d/%d' % (m, sum(e['success'] for e in results if e['kind'] == m), sum(1 for e in results if e['kind'] == m)) for m in MODES)
        if donor_goal is not None:
            msg += '  instructed-task %d' % sum(bool(e['instructed_task_done']) for e in results if e['kind'] == 'wrong')
        print('TASK_DONE %s task %d  %s  %.0f s  %.4f s/tick' % (
            name, tid, msg, time.monotonic() - t_task, (time.monotonic() - t_task) / max(1, ticks_total)), flush=True)
    s = summarize_run(out, name, task_ids, settings)
    print('RUN_DONE %s  wrong %s  empty %s  (%d/%d tasks)' % (name, s['wrong_rate'], s['empty_rate'], s['tasks_done'], len(task_ids)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
