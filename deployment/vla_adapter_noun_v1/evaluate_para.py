"""VLA-Adapter（官方 LIBERO-Goal-Pro）在 LIBERO-Para 全部换说法上的评测（2026-12-20）。

方案和事先写下的预测：docs/COMPETING_TASK_PREDICTIONS_20261220_en.md（已发给老师，不再改）。
由 deployment/vla_adapter_eval_v1/evaluate_vla_adapter.py 改出，模型输入、动作处理、环境设置、每回合 seed(0) 完全相同。不同之处：
  - 每条指令用官方初始状态 0..4；顺序是先跑完状态 0 的全部指令，再跑状态 1，依此类推；
  - 每一步检查 Goal 十个任务的目标条件，记录各自第一次成立的步数；本任务成功时结束回合，别的任务完成时不结束；
  - 记录每个物体离开原位的最大距离、抽屉和炉子开关的最大变化；
  - 每一步都渲染图像，和原程序一样（试过只在需要时渲染：只快 4%，而且 6 个核对回合里有 1 个结果变了，所以不用）；
  - 可以用 --part 0/2 和 --part 1/2 同时开两个程序，各跑一半，互不重叠；
  - 同一任务内文字完全相同（不分大小写，模型会转成小写）的指令只跑一次，因为模型输出没有随机性；
  - 每个回合结束立刻存盘，中断后重新运行同一条命令就接着跑；程序出错会停下，不会把错误记成失败。
每个回合第一次看图时，另存一个 npz（repr/state<S>_task<T>/），以后算预测指标不用重跑：
  - C：模型看到图像和指令时，指令各词在全部 25 层的表示 [层, 词, 896]；
  - D：交给动作模块的 64 个动作查询向量，全部 25 层 [层, 64, 896]；
  - E：第一段 8 步动作（归一化的，反归一化之前）；另存机器人状态和第一帧图像的指纹，不同的图像各存一份。
  B（只读指令、不看图）和初始状态无关，由 extract_language.py 单独保存。
本脚本只保存，不计算任何"差距"或其他预测指标。

用法见 run_local_para.ps1。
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
MAX_TICKS, SETTLE, CHUNK = 300, 10, 8
MOVABLE = ['akita_black_bowl_1', 'cream_cheese_1', 'wine_bottle_1', 'plate_1']


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def load_done(path):
    """已完成的回合。最后一行如果没写完整（断电），丢掉它。"""
    if not path.exists():
        return {}
    good, rows = [], {}
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            break
        good.append(line); rows[r['key']] = r
    text = ''.join(g + '\n' for g in good)
    if text != path.read_text(encoding='utf-8'):
        tmp = path.with_suffix('.tmp'); tmp.write_text(text, encoding='utf-8'); os.replace(tmp, path)
    return rows


def plan(mode):
    """返回 [(task_id, 文字, [指令编号…])]，每个任务内按文字去重，原指令排最前。"""
    D = read(HERE / 'para_texts.json')
    src = {'full': D['originals'] + D['paraphrases'], 'originals': D['originals']}.get(mode)
    if mode == 'old_wordings':      # 核对用：以前评测过的 50 条换说法
        rows = [r for r in read(ROOT / 'deployment/vla_adapter_eval_v1/eval_texts.json')['tasks'] if r['suite'] == 'libero_goal']
        src = [{'id': 'old_eval%d_text%d' % (r['task_id'], k), 'task_id': r['task_id'], 'text': x}
               for r in rows for k, x in enumerate(r['texts']) if k]
    out = {}
    for p in src:
        out.setdefault((p['task_id'], ' '.join(p['text'].lower().split())), [p['text'], []])[1].append(p['id'])
    return [(t, v[0], v[1]) for (t, _), v in out.items()]


class Recorder:
    """只读地截取第一次看图时的内部表示，不改变模型的输入和输出。"""

    def __init__(self, model, action_head, processor, out):
        self.on = False; self.got = {}; self.out = out; self.tok = processor.tokenizer
        lm, pa, pred = model.language_model.forward, action_head.predict_action, model.predict_action

        def lm_forward(*a, **k):
            o = lm(*a, **k)
            if self.on:
                self.got['hidden'] = o.hidden_states
            return o

        def head(h, *a, **k):
            o = pa(h, *a, **k)
            if self.on:
                self.got['head_in'] = h; self.got['chunk'] = o
            return o

        def predict(*a, **k):
            if self.on:
                self.got['ids'] = k['input_ids']
            return pred(*a, **k)
        model.language_model.forward = lm_forward; action_head.predict_action = head; model.predict_action = predict
        self.image_tokens = action_head.num_task_tokens

    def span(self, text, ids):
        """指令文字在提示词里对应的词的位置。"""
        a = '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '
        low = text.lower(); prompt = a + low + '?<|im_end|>\n<|im_start|>assistant\n'
        e = self.tok(prompt, return_offsets_mapping=True)
        if list(e['input_ids']) != list(ids):
            raise RuntimeError('提示词和模型实际收到的不一致: ' + text)
        pos = [i for i, (x, y) in enumerate(e['offset_mapping']) if y > len(a) and x < len(a) + len(low) and y > x]
        return pos[0], pos[-1] + 1

    def save(self, path, text, obs):
        import numpy as np
        import torch
        ids = self.got['ids'][0].tolist(); i, j = self.span(text, ids)
        shift = self.got['hidden'][0].shape[1] - (len(ids) + 64 + 1)      # 图像向量插在第一个词后面
        if shift != self.image_tokens:
            raise RuntimeError('图像向量个数不对: %d' % shift)
        half = lambda x: x.float().cpu().numpy().astype(np.float16)
        C = np.stack([half(h[0, shift + i:shift + j]) for h in self.got['hidden']])
        D = half(self.got['head_in'][0, :, self.image_tokens:])
        E = self.got['chunk'].float().cpu().numpy().reshape(8, 7)
        if C.shape[0] != 25 or D.shape != (25, 64, 896) or not (np.isfinite(C).all() and np.isfinite(D).all() and np.isfinite(E).all()):
            raise RuntimeError('表示的形状或数值不对')
        imgs = [np.asarray(obs[k]) for k in ('agentview_image', 'robot0_eye_in_hand_image')]
        name = [hashlib.sha256(x.tobytes()).hexdigest()[:16] for x in imgs]
        folder = self.out / 'repr/first_images'; folder.mkdir(parents=True, exist_ok=True)
        for x, n in zip(imgs, name):
            if not (folder / (n + '.npy')).exists():
                np.save(folder / (n + '.npy'), x)
        path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name('tmp_' + path.name)
        with tmp.open('wb') as f:
            np.savez(f, C=C, D=D, E=E, ids=np.array(ids[i:j]), state=np.concatenate((obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos'])), images=np.array(name))
        os.replace(tmp, path); self.got = {}


def keep_awake(on):
    if os.name == 'nt':     # 只在本程序运行期间阻止自动睡眠；不改系统设置，屏幕照常可以关
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--mode', choices=['full', 'originals', 'old_wordings'], default='full')
    ap.add_argument('--states', type=int, nargs='*', default=[0, 1, 2, 3, 4])
    ap.add_argument('--tasks', type=int, nargs='*', default=list(range(10)))
    ap.add_argument('--only', nargs='*', help='核对用：只跑这些 指令编号:状态')
    ap.add_argument('--part', default='0/1', help='同时开两个程序时用：0/2 和 1/2')
    ap.add_argument('--trace', action='store_true', help='诊断用：记录每次看图时图像、状态、动作的指纹')
    ap.add_argument('--max-episodes', type=int, default=None)
    args = ap.parse_args()
    if args.mode != 'full' and args.output.name.startswith('formal'):
        raise ValueError('核对用的回合不能写进正式结果文件夹')

    vla_root = ROOT / 'training_cache/vla_adapter_src'; ckpt = ROOT / 'training_cache/vla_adapter_ckpt/LIBERO-Goal-Pro'
    libero_root = ROOT / 'training_cache/libero_author_8f1084e'; base = libero_root / 'libero/libero'
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg_dir = out / '_libero_config'; cfg_dir.mkdir(exist_ok=True)
    import yaml
    (cfg_dir / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'),
        'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'), 'datasets': str(cfg_dir)}), encoding='utf-8')
    tmp = ROOT / 'training_cache/tmp'
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg_dir), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      TMP=str(tmp / 'vla'), TEMP=str(tmp / 'vla'), HF_HOME=str(tmp / 'hf_home'), MPLCONFIGDIR=str(tmp / 'mpl'),
                      WANDB_MODE='disabled', TF_CPP_MIN_LOG_LEVEL='3')
    os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl')

    items = plan(args.mode)
    part, parts = (int(x) for x in args.part.split('/'))
    todo = []; total = 0
    for s in args.states:
        for t in args.tasks:
            if (s + t) % parts != part:
                continue
            f = out / ('state%d_task%d.jsonl' % (s, t)); done = load_done(f)
            block = [(x, ids) for tt, x, ids in items if tt == t and '%s:%d' % (ids[0], s) not in done
                     and (not args.only or '%s:%d' % (ids[0], s) in args.only)]
            total += len(done) + len(block)
            if block:
                todo.append((s, t, f, block))
    left = sum(len(b[3]) for b in todo)
    print('共 %d 个回合，还剩 %d 个。随时可以按 Ctrl+C 停止，重新运行就接着跑。' % (total, left), flush=True)
    if not left:
        print('ALL_DONE', flush=True); return 0

    os.chdir(vla_root)
    sys.argv.append('libero')       # VLA-Adapter 按命令行里有没有 "libero" 选常数
    sys.path[:0] = [str(vla_root), str(libero_root)]
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import numpy as np
    import torch
    import libero.libero.envs.bddl_utils as BDDLUtils
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
    from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, resize_image_for_policy
    from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model, invert_gripper_action, \
        normalize_gripper_action, set_seed_everywhere
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
    if (NUM_ACTIONS_CHUNK, PROPRIO_DIM) != (CHUNK, 8):
        raise RuntimeError('VLA-Adapter 没有选到 LIBERO 的常数')

    class Cfg:
        model_family = 'openvla'; pretrained_checkpoint = str(ckpt); use_l1_regression = True; use_minivlm = True
        num_diffusion_steps = 50; use_film = False; num_images_in_input = 2; use_proprio = True; center_crop = True
        num_open_loop_steps = CHUNK; unnorm_key = 'libero_goal'; load_in_8bit = False; load_in_4bit = False
        task_suite_name = 'libero_goal'; save_version = 'vla-adapter'; use_pro_version = True
    cfg = Cfg()
    set_seed_everywhere(7)
    model = get_model(cfg); model.set_version(cfg.save_version)
    if cfg.unnorm_key not in model.norm_stats:
        cfg.unnorm_key = 'libero_goal_no_noops'
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    action_head = get_action_head(cfg, model.llm_dim); processor = get_processor(cfg)
    resize_size = get_image_resize_size(cfg)
    rec = Recorder(model, action_head, processor, out)

    tasks = {r['task_id']: r for r in read(ROOT / 'deployment/vla_adapter_eval_v1/eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'}
    goals = {t: BDDLUtils.robosuite_parse_problem(str(base / r['bddl']))['goal_state'] for t, r in tasks.items()}
    settings = {'model_safetensors_sha256': sha(ckpt / 'model.safetensors'), 'action_head_sha256': sha(next(ckpt.glob('action_head--*.pt'))),
                'para_texts_sha256': sha(HERE / 'para_texts.json'), 'ambiguous_list_sha256': sha(HERE / 'ambiguous_list.json'),
                'mode': args.mode, 'max_ticks': MAX_TICKS, 'settle': SETTLE, 'env_seed': 0, 'image': 256}
    sf = out / 'settings.json'
    if sf.exists() and read(sf) != settings:
        raise ValueError('输出文件夹里已有不同设置的结果，不混在一起: %s' % out)
    sf.write_text(json.dumps(settings, indent=1), encoding='utf-8')

    def joints(inner, name):
        return np.concatenate([np.atleast_1d(inner.sim.data.get_joint_qpos(j)) for j in inner.get_object(name).joints])

    keep_awake(True)
    started = time.monotonic(); n = 0; last = 0.0
    try:
        for s, t, f, block in todo:
            r = tasks[t]; bddl = base / r['bddl']; init_file = base / r['init_states']
            if sha(bddl) != r['bddl_sha256'] or sha(init_file) != r['init_states_sha256']:
                raise ValueError('BDDL 或初始状态文件和以前评测时不同: ' + r['task'])
            init = np.asarray(torch.load(init_file, weights_only=False))[s]
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, ignore_done=True,
                                     horizon=MAX_TICKS + SETTLE + 50)
            inner = env.env
            holds = lambda g: all(inner._eval_predicate(x) for x in goals[g])
            for text, ids in block:
                env.seed(0); env.reset()
                obs = env.set_init_state(init)
                for _ in range(SETTLE):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                first = {g: 0 for g in goals if holds(g)}
                pos0 = {m: inner.sim.data.body_xpos[inner.obj_body_id[m]].copy() for m in MOVABLE}; moved = dict.fromkeys(MOVABLE, 0.0)
                fix0 = {m: joints(inner, m) for m in ('wooden_cabinet_1', 'flat_stove_1')}; fmoved = {m: np.zeros(len(v)) for m, v in fix0.items()}
                eef0 = obs['robot0_eef_pos'].copy(); path = 0.0; ticks = 0; grip = []; success = False; queue = []; trace = []
                while ticks < MAX_TICKS:
                    if not queue:
                        ob = {'full_image': resize_image_for_policy(get_libero_image(obs), resize_size),
                              'wrist_image': resize_image_for_policy(get_libero_wrist_image(obs), resize_size),
                              'state': np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']))}
                        rec.on = ticks == 0
                        queue = list(get_action(cfg, model, ob, text, processor=processor, action_head=action_head,
                                                proprio_projector=proprio_projector, noisy_action_projector=None, use_film=False, use_minivlm=True))
                        if rec.on:
                            rep = 'repr/state%d_task%d/%s.npz' % (s, t, ids[0]); rec.save(out / rep, text, obs); rec.on = False
                        if args.trace:
                            h8 = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:8]
                            trace.append([h8(obs['agentview_image']), h8(obs['robot0_eye_in_hand_image']), h8(env.get_sim_state()), h8(np.asarray(queue))])
                    action = invert_gripper_action(normalize_gripper_action(np.asarray(queue.pop(0)), binarize=True))
                    before = obs['robot0_eef_pos'].copy()
                    obs, _, _, _ = env.step(action.tolist()); ticks += 1; grip.append(float(action[6]))
                    path += float(np.linalg.norm(obs['robot0_eef_pos'] - before))
                    for g in goals:
                        if g not in first and holds(g):
                            first[g] = ticks
                    for m in MOVABLE:
                        moved[m] = max(moved[m], float(np.linalg.norm(inner.sim.data.body_xpos[inner.obj_body_id[m]] - pos0[m])))
                    for m in fix0:
                        fmoved[m] = np.maximum(fmoved[m], np.abs(joints(inner, m) - fix0[m]))
                    if env.check_success():
                        success = True; break
                sg = np.sign(np.array(grip)); sg = sg[sg != 0]
                row = {'key': '%s:%d' % (ids[0], s), 'ids': ids, 'task_id': t, 'state': s, 'text': text, 'success': bool(success), 'ticks': ticks,
                       'goal_first_tick': {str(g): v for g, v in sorted(first.items())}, 'moved_m': {m: round(v, 4) for m, v in moved.items()},
                       'fixture_moved': {m: [round(float(x), 4) for x in v] for m, v in fmoved.items()}, 'repr': rep, 'eef_path': path,
                       'eef_displacement': float(np.linalg.norm(obs['robot0_eef_pos'] - eef0)), 'gripper_switches': int(np.sum(sg[1:] != sg[:-1]))}
                if args.trace:
                    row['trace'] = trace
                with f.open('a', encoding='utf-8') as h:
                    h.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); h.flush(); os.fsync(h.fileno())
                n += 1; now = time.monotonic()
                if now - last > 60 or n == left:
                    rate = (now - started) / n; last = now
                    print('%s  已完成 %d/%d  每回合 %.1f 秒  预计还要 %.1f 小时  (状态 %d 任务 %d)' % (
                        time.strftime('%m-%d %H:%M'), total - left + n, total, rate, rate * (left - n) / 3600, s, t), flush=True)
                if args.max_episodes and n >= args.max_episodes:
                    env.close(); print('STOPPED max episodes', flush=True); return 3
            env.close()
        print('ALL_DONE', flush=True)
        return 0
    except KeyboardInterrupt:
        print('\n已停止，进度已保存。重新运行同一条命令就接着跑。', flush=True); return 130
    finally:
        keep_awake(False)
        print('本次跑了 %d 个回合，%.1f 分钟' % (n, (time.monotonic() - started) / 60), flush=True)


if __name__ == '__main__':
    sys.exit(main())
