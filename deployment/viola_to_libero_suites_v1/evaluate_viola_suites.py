"""VIOLA 模型（作业 243465）在 LIBERO 正式套件上的零样本评测。计划：docs/VIOLA_TO_LIBERO_SUITES_PLAN_20261202.md

和四条件评测的“原指令”部分用同样的初始状态、随机种子、噪声、步数和执行方式（直接调用那个包里的函数）。
每个任务单独存 task_<id>.json，中断后重跑会跳过已完成的任务。只在本机用。

  training_cache/libero_native_env_v1/Scripts/python.exe -X utf8 deployment/viola_to_libero_suites_v1/evaluate_viola_suites.py \
      --suite libero_object --text libero --output-root reports/viola_to_libero_suites_20261202
"""
import argparse
import collections
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'deployment/libero_four_conditions_eval_v1'
sys.path[:0] = [str(PKG), str(PKG / 'code'), str(PKG / 'vendor')]
import evaluate_four_conditions as four  # noqa: E402  只用它的函数和常数，不运行它的 main

POLICY = ROOT / 'reports/viola_native_243465/policy.pt'
POLICY_SHA256 = 'b9a9ad857d41dfb1cfee3c49ea909c68d9a1ed910050bc7a5f95ae124deda3e1'
LIFT_M = 0.05
# 2026-12-02 电脑因内存用完死机后加的保护：任何一条不满足就立刻退出（退出码 3），当前任务不写结果，重跑会重做
MIN_FREE_RAM_GB, MIN_FREE_COMMIT_GB, MAX_OWN_GB = 3.0, 5.0, 16.0


class MemoryGuard(threading.Thread):
    """每 0.5 秒检查一次内存，每 10 秒往 log 写一行。"""

    def __init__(self, log):
        super().__init__(daemon=True)
        import ctypes
        import psutil

        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                'total_ram', 'free_ram', 'total_commit', 'free_commit', 'total_virtual', 'free_virtual', 'extended')]
        self.ctypes, self.status, self.process, self.log, self.peak = ctypes, Status(), psutil.Process(), log, 0.0
        self.status.length = ctypes.sizeof(Status)

    def read(self):
        if not self.ctypes.windll.kernel32.GlobalMemoryStatusEx(self.ctypes.byref(self.status)):
            raise OSError('GlobalMemoryStatusEx failed')
        own = self.process.memory_info().private / 2**30
        self.peak = max(self.peak, own)
        return self.status.free_ram / 2**30, self.status.free_commit / 2**30, own

    def check(self, note=False):
        ram, commit, own = self.read()
        bad = ram < MIN_FREE_RAM_GB or commit < MIN_FREE_COMMIT_GB or own > MAX_OWN_GB
        if bad or note:
            line = '%s pid %d free_ram %.1f free_commit %.1f own %.1f peak %.1f GB%s' % (
                time.strftime('%H:%M:%S'), self.process.pid, ram, commit, own, self.peak, '  MEMORY_STOP' if bad else '')
            with open(self.log, 'a', encoding='utf-8') as f:
                f.write(line + '\n')
            if bad:
                print(line, flush=True); os._exit(3)

    def run(self):
        i = 0
        while True:
            try:
                self.check(note=i % 20 == 0)
            except Exception as e:  # 保护失效时宁可停下
                print('MEMORY_STOP guard error', repr(e), flush=True); os._exit(3)
            i += 1; time.sleep(0.5)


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
    ap.add_argument('--suite', choices=['libero_object', 'libero_goal', 'libero_spatial'], required=True)
    ap.add_argument('--text', choices=['libero', 'viola_sort'], required=True, help='libero=LIBERO 原指令；viola_sort=VIOLA 训练时的句子')
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--tasks', type=int, nargs='*')
    ap.add_argument('--smoke', action='store_true', help='每个任务 2 个回合，最多 40 步')
    args = ap.parse_args()
    proto = four.read(PKG / 'protocol.json')
    libero_root = ROOT / proto['local_libero_root']; base = libero_root / 'libero/libero'
    dino, clip = Path(proto['local_dino_assets']), Path(proto['local_clip_assets'])
    out_root = args.output_root.resolve(); out = out_root / ('%s_%s' % (args.suite, args.text)); out.mkdir(parents=True, exist_ok=True)
    guard = MemoryGuard(out_root / 'memory_log.txt'); guard.check(note=True); guard.start()
    cfg = out_root / '_libero_config'; cfg.mkdir(exist_ok=True)
    import yaml
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'),
        'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'), 'datasets': str(cfg)}), encoding='utf-8')
    os.environ.update(LIBERO_CONFIG_PATH=str(cfg), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MUJOCO_GL='glfw')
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
    torch.backends.cudnn.benchmark = False
    if four.sha(POLICY) != POLICY_SHA256:
        raise ValueError('VIOLA policy 文件和 243465 的记录不同')
    payload = torch.load(POLICY, map_location='cpu', weights_only=False)
    if (payload.get('format') != 'viola-native-policy-v1' or payload.get('update') != 8192 or payload.get('libero_data_used')
            or payload.get('action_contract') != 'native_osc_pose7_close_positive_20hz_v1' or list(payload['tasks']) != ['sort', 'stack']):
        raise ValueError('不是 243465 的 VIOLA 模型')
    model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
    model = model.cuda().requires_grad_(False).eval(); normalizer = payload['normalizer']
    texts = four.read(PKG / 'eval_texts.json')
    rows = {r['task_id']: r for r in texts['tasks'] if r['suite'] == args.suite}
    weights = check_assets(dino, clip, proto['text_binding'])
    config = CLIPTextConfig.from_dict(four.read(PKG / 'text_config.json')); config._attn_implementation = 'eager'
    text_model = restore_text(CLIPTextModel(config), weights).cuda().requires_grad_(False).eval()
    with torch.no_grad():
        # 先取出原指令那一行的 token，再编码
        ids = torch.tensor(texts['input_ids'], device='cuda'); amask = torch.tensor(texts['attention_mask'], device='cuda')
        first = [rows[t]['text_rows'][0] for t in sorted(rows)]
        language = {t: text_model(input_ids=ids[r:r + 1], attention_mask=amask[r:r + 1]).last_hidden_state.float() for t, r in zip(sorted(rows), first)}
    masks = {t: amask[r:r + 1] for t, r in zip(sorted(rows), first)}
    del text_model; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(dino)).cuda().requires_grad_(False).eval()
    max_ticks = 40 if args.smoke else four.MAX_TICKS[args.suite]
    settings = {'policy': str(POLICY), 'policy_sha256': POLICY_SHA256, 'libero_data_used_for_training': False, 'suite': args.suite,
                'text_mode': args.text, 'max_ticks': max_ticks, 'settle_ticks': four.SETTLE, 'execute_per_sample': four.EXECUTE,
                'parallel': args.parallel, 'smoke': args.smoke, 'lift_threshold_m': LIFT_M,
                'eval_texts_sha256': four.sha(PKG / 'eval_texts.json')}
    old = out / 'evaluation_settings.json'
    if old.exists() and any(four.read(old)[k] != settings[k] for k in ('policy_sha256', 'text_mode', 'max_ticks', 'smoke', 'eval_texts_sha256')):
        raise ValueError('输出文件夹里已有不同设置的结果: ' + str(out))
    four.write(old, settings)
    for tid in sorted(rows):
        if args.tasks and tid not in args.tasks:
            continue
        task_file = out / ('task_%d.json' % tid)
        if task_file.exists():
            print('SKIP', out.name, 'task', tid, flush=True); continue
        r = rows[tid]; bddl = base / r['bddl']; init_file = base / r['init_states']
        if four.sha(bddl) != r['bddl_sha256'] or four.sha(init_file) != r['init_states_sha256']:
            raise ValueError('BDDL 或初始状态文件不同: ' + r['task'])
        init_states = np.asarray(torch.load(init_file, weights_only=False))
        plan = [e for e in four.episode_plan(args.suite, tid, args.smoke) if e['kind'] == 'original']
        if args.text == 'libero':
            lang, lmask, given = language[tid], masks[tid], r['texts'][0]
        else:
            lang, lmask, given = payload['language'][:1].cuda().float(), payload['attention_mask'][:1].cuda(), payload['tasks']['sort']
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
            s = {'env': env, 'ep': ep, 'obs': obs, 'ticks': 0, 'calls': 0, 'success': False, 'eef0': obs['robot0_eef_pos'].copy(), 'path': 0.0,
                 'dist': [], 'height': [], 'frames': [Image.fromarray(obs['agentview_image'][::-1].copy())] if ep['init_state'] == 0 else None}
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
                    s['obs'], _, _, _ = s['env'].step(action.copy()); s['ticks'] += 1
                    s['path'] += float(np.linalg.norm(s['obs']['robot0_eef_pos'] - before)); track(s)
                    if s['env'].check_success():
                        s['success'] = True; break
                if s['frames'] is not None:
                    s['frames'].append(Image.fromarray(s['obs']['agentview_image'][::-1].copy()))
                if not s['success'] and s['ticks'] < max_ticks:
                    still.append(s); continue
                results.append(dict(s['ep'], instruction=given, success=bool(s['success']), ticks=s['ticks'], calls=s['calls'],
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
        four.write(task_file, {'task_id': tid, 'task': r['task'], 'suite': args.suite, 'target': target, 'instruction_given': given,
                               'episodes': results, 'seconds': time.monotonic() - t0,
                               'environments': len(envs), 'peak_private_gb': guard.peak})
        print('TASK_DONE %s task %d  success %d/%d  lifted %s  %.0f s  %d envs  peak %.1f GB' % (out.name, tid, sum(e['success'] for e in results), len(results),
              sum(bool(e['target_lifted']) for e in results) if results[0]['target_lifted'] is not None else '-', time.monotonic() - t0, len(envs), guard.peak), flush=True)
    s = summarize(out, sorted(rows), settings)
    print('RUN_DONE %s  success %d/%d  (%d/10 tasks)' % (out.name, s['successes'], s['episodes'], s['tasks_done']), flush=True)


if __name__ == '__main__':
    main()
