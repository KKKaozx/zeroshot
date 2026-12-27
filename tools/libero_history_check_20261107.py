"""检查：LIBERO 域内抓取任务加上"过去 0.8 秒的运动"是否更好。规则见 docs/LIBERO_HISTORY_INPUT_CHECK_20261107.md。
只读 deployment/libero_native_grasp_v1（不改动），全部在本机运行。

用法（LIBERO 环境 training_cache/libero_native_env_v1/Scripts/python.exe）：
  tools/libero_history_check_20261107.py encode          # DINO 特征 + 过去运动特征，存到 caches/
  tools/libero_history_check_20261107.py train A|B       # A 原配方，B 加过去运动
  tools/libero_history_check_20261107.py eval A|B        # demo 25-49，共 25 个回合
  tools/libero_history_check_20261107.py summary
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'deployment/libero_native_grasp_v1'
sys.path[:0] = [str(PKG), str(PKG / 'code'), str(PKG / 'vendor'), str(ROOT / 'diagnostics')]
CACHE = ROOT / 'caches/libero_history_check_20261107'
OUT = ROOT / 'reports/libero_history_check_20261107'
DATA = ROOT.parent / 'dataset/LIBERO/libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate_demo.hdf5'
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'
CLIP = next((ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())
LIBERO_PKG = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
STRIDE, STEPS = 2, 8                      # 过去 0.1..0.8 秒
HISTORY_DIM = STEPS * 5
EVAL_DEMOS = list(range(25, 50))
UPDATES = 4096


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def history_rows(ee, grip, i):
    """ee[T,3], grip[T,2]，返回第 i 帧的 40 维原始过去运动（末端位移 3 + 手指 2，按 0.1..0.8 秒排列）。"""
    rows = []
    for k in range(1, STEPS + 1):
        j = max(i - STRIDE * k, 0)
        rows.append(np.concatenate((ee[j] - ee[i], grip[j])))
    return np.concatenate(rows).astype(np.float32)


# ---------------------------------------------------------------- 编码
def encode():
    import h5py
    import torch
    from transformers import CLIPTextModel, CLIPTextConfig
    from frozen_encoders import text_weights, restore_text
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from native_data import prepare_pixels
    CACHE.mkdir(parents=True, exist_ok=True)
    if (CACHE / 'visual_f16.npy').exists():
        raise FileExistsError('cache exists; no overwrite')
    with np.load(PKG / 'inputs.npz') as z:
        images, demo_id, obs_index, split = z['images'], z['demo_id'], z['obs_index'], z['split']
        input_ids, attention_mask = z['input_ids'], z['attention_mask']
    # 过去运动
    raw = np.zeros((len(images), HISTORY_DIM), np.float32)
    with h5py.File(DATA, 'r') as f:
        for d in np.unique(demo_id):
            ee, grip = f[f'data/demo_{d}/obs/ee_pos'][()], f[f'data/demo_{d}/obs/gripper_states'][()]
            for row in np.flatnonzero(demo_id == d):
                raw[row] = history_rows(ee, grip, int(obs_index[row]))
    train = raw[split == 0]
    mean, std = train.mean(0), np.maximum(train.std(0), 1e-4)
    np.savez(CACHE / 'history.npz', raw=raw, features=((raw - mean) / std).astype(np.float32), mean=mean, std=std)
    # 文本
    config = CLIPTextConfig.from_dict(json.loads((PKG / 'text_config.json').read_text(encoding='utf-8')))
    config._attn_implementation = 'eager'
    text = restore_text(CLIPTextModel(config), text_weights(CLIP)).cuda().eval()
    with torch.no_grad():
        language = text(input_ids=torch.as_tensor(input_ids, device='cuda'),
                        attention_mask=torch.as_tensor(attention_mask, device='cuda')).last_hidden_state.cpu()
    torch.save({'language': language, 'attention_mask': torch.as_tensor(attention_mask)}, CACHE / 'language.pt')
    del text; torch.cuda.empty_cache()
    # 画面
    vision = FrozenDinoVision(dino_config(DINO)).cuda().requires_grad_(False).eval()
    bank = np.lib.format.open_memmap(CACHE / 'visual_f16.npy.tmp', mode='w+', dtype=np.float16, shape=(len(images), 257, 1024))
    started = time.time()
    with torch.no_grad():
        for s in range(0, len(images), 16):
            bank[s:s + 16] = vision(pixel_values=prepare_pixels(images[s:s + 16]).cuda()).last_hidden_state.half().cpu().numpy()
            if s % 800 == 0:
                print('ENCODE', s, len(images), round(time.time() - started), flush=True)
    bank.flush(); del bank
    os.replace(CACHE / 'visual_f16.npy.tmp', CACHE / 'visual_f16.npy')
    print('ENCODED', len(images), round(time.time() - started), 's', flush=True)


# ---------------------------------------------------------------- 模型
def make_policy(variant, config):
    import torch
    from torch import nn
    from native_policy import NativeActionPolicy

    class HistoryPolicy(NativeActionPolicy):
        def __init__(self, config):
            super().__init__(config)       # 基础部分的初始化和 A 完全相同
            self.history_projection = nn.Linear(HISTORY_DIM, config.get('context_dim', 1024), bias=False)
            nn.init.zeros_(self.history_projection.weight)

        def context(self, visual, language, attention_mask, proprio, history=None):
            return super().context(visual, language, attention_mask, proprio) + self.history_projection(history)

    if variant == 'A':
        base = NativeActionPolicy(config)
        base.context_full = lambda v, l, m, p, h=None: base.context(v, l, m, p)
        return base
    model = HistoryPolicy(config)
    model.context_full = model.context
    return model


def seed_all(value):
    import torch
    np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)


# ---------------------------------------------------------------- 训练
def save_policy(path, variant, model, protocol, normalizer, hist, lang):
    import torch
    torch.save({'variant': variant, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 'model_config': protocol['model'],
                'normalizer': normalizer, 'history_mean': hist['mean'], 'history_std': hist['std'],
                'language': lang['language'], 'attention_mask': lang['attention_mask']}, path)


def train(variant, updates=UPDATES, run=None, checkpoints=()):
    """run：输出目录名（默认等于 variant）；updates > 4096 时，前 4096 个批次沿用原包，其余按同规则用种子 43 抽取。"""
    import torch
    from native_data import decode_actions
    out = OUT / (run or variant)
    if (out / 'policy.pt').exists():
        raise FileExistsError(f'{out}/policy.pt exists; no overwrite')
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((PKG / 'protocol.json').read_text(encoding='utf-8'))
    normalizer = json.loads((PKG / 'normalizer.json').read_text(encoding='utf-8'))
    with np.load(PKG / 'inputs.npz') as z:
        a = {k: z[k] for k in ('proprio', 'targets', 'mask', 'raw_targets', 'previous_action', 'split')}
    with np.load(PKG / 'plan.npz') as z:
        batches = z['batches']
    assert batches.shape == (UPDATES, 16) and np.all(a['split'][batches] == 0)
    if updates > UPDATES:
        extra = np.random.default_rng(43).choice(np.flatnonzero(a['split'] == 0), size=(updates - UPDATES, 16), replace=True)
        batches = np.concatenate([batches, extra])
    hist = np.load(CACHE / 'history.npz')
    lang = torch.load(CACHE / 'language.pt')
    torch.backends.cudnn.benchmark = False
    visual = torch.from_numpy(np.load(CACHE / 'visual_f16.npy')).cuda()           # fp16，约 1.8 GB
    state, target, valid = (torch.from_numpy(a[k]).cuda() for k in ('proprio', 'targets', 'mask'))
    history = torch.from_numpy(hist['features']).cuda()
    language, lmask = lang['language'].cuda(), lang['attention_mask'].cuda()
    seed_all(42)
    model = make_policy(variant, protocol['model']).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    started, log = time.time(), []
    for i in range(updates):
        model.train(); seed_all(420001 + i)
        ix = torch.as_tensor(batches[i], device='cuda')
        ctx = model.context_full(visual[ix].float(), language.expand(16, -1, -1), lmask.expand(16, -1), state[ix], history[ix])
        loss = model.loss(target[ix], valid[ix], ctx)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
        log.append({'update': i + 1, 'loss': float(loss), 'gradient_norm': float(norm)})
        if i in (0, 49) or (i + 1) % 256 == 0:
            print('UPDATE', run or variant, i + 1, round(float(loss), 4), round(time.time() - started), 's', flush=True)
        if i + 1 in checkpoints:
            save_policy(out / f'policy_{i + 1}.pt', variant, model, protocol, normalizer, hist, lang)
    train_seconds = time.time() - started
    # 离线误差：训练帧和真正的开发帧（demo 20-24）各取 128 个
    metrics, saved = {}, {}
    for role, rows in (('train', np.flatnonzero(a['split'] == 0)), ('development', np.flatnonzero(a['split'] == 1))):
        ids = rows[np.linspace(0, len(rows) - 1, 128).round().astype(int)]
        model.eval(); draws = []
        with torch.no_grad():
            for value in (1101, 1102, 1103):
                seed_all(value); parts = []
                for s in range(0, len(ids), 16):
                    ix = torch.as_tensor(ids[s:s + 16], device='cuda'); n = len(ix)
                    ctx = model.context_full(visual[ix].float(), language.expand(n, -1, -1), lmask.expand(n, -1), state[ix], history[ix])
                    parts.append(model.sample(ctx).cpu().numpy())
                draws.append(np.concatenate(parts))
        pred = decode_actions(np.stack(draws), normalizer)
        truth, m = a['raw_targets'][ids][None], a['mask'][ids][None]
        mse = lambda v: float((((v[..., :6] - truth[..., :6]) ** 2) * m).sum() / (m.sum() * 3 * 6))
        mean = np.broadcast_to(np.asarray(normalizer['train_action_mean']), pred.shape)
        held = np.broadcast_to(a['previous_action'][ids][None, :, None, :], pred.shape)
        metrics[role] = {'motion6_mse': mse(pred), 'train_mean_mse': mse(mean), 'previous_held_mse': mse(held), 'windows': len(ids)}
        saved[role + '_predictions'], saved[role + '_indices'] = pred, ids
    np.savez_compressed(out / 'predictions.npz', **saved)
    save_policy(out / 'policy.pt', variant, model, protocol, normalizer, hist, lang)
    np.save(out / 'loss.npy', np.array([r['loss'] for r in log], np.float32))
    report = {'variant': variant, 'run': run or variant, 'updates': updates, 'train_seconds': train_seconds, 'final_loss_mean_last256': float(np.mean([r['loss'] for r in log[-256:]])),
              'metrics': metrics, 'peak_gib': torch.cuda.max_memory_reserved() / 1024 ** 3,
              'rule': 'docs/LIBERO_HISTORY_INPUT_CHECK_20261107.md'}
    write(out / 'train_report.json', report); print('TRAINED', json.dumps(report), flush=True)


# ---------------------------------------------------------------- 评测
def evaluate(variant, tag='rollouts', trace=False, run=None, policy='policy.pt'):
    """trace=True 时每个控制步记录碗、盘子、末端和夹爪的位置，用于判断失败发生在哪个环节。"""
    import h5py
    import torch
    import yaml
    from PIL import Image
    out = OUT / (run or variant) / tag
    if (out / 'report.json').exists():
        raise FileExistsError(f'{out}/report.json exists; no overwrite')
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / 'libero_config'; cfg.mkdir(exist_ok=True)
    (cfg / 'config.yaml').write_text(yaml.safe_dump({'benchmark_root': str(LIBERO_PKG), 'bddl_files': str(LIBERO_PKG / 'bddl_files'),
        'init_states': str(LIBERO_PKG / 'init_files'), 'assets': str(LIBERO_PKG / 'assets'), 'datasets': str(ROOT.parent / 'dataset/LIBERO')}), encoding='utf-8')
    os.environ.update(MUJOCO_GL='glfw', LIBERO_CONFIG_PATH=str(cfg), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from native_data import TASK, proprio_features, prepare_pixels, decode_actions
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from run_libero_native_interface_20261020 import relocate_xml
    import robosuite
    from libero.libero.envs import OffScreenRenderEnv
    payload = torch.load(OUT / (run or variant) / policy, map_location='cpu', weights_only=False)
    model = make_policy(variant, payload['model_config']); model.load_state_dict(payload['state'], strict=True)
    model = model.cuda().eval()
    vision = FrozenDinoVision(dino_config(DINO)).cuda().requires_grad_(False).eval()
    language, lmask, normalizer = payload['language'].cuda(), payload['attention_mask'].cuda(), payload['normalizer']
    hmean, hstd = payload['history_mean'], payload['history_std']
    report = {'variant': variant, 'run': run or variant, 'policy': policy, 'task': TASK, 'episodes': [], 'rule': 'docs/LIBERO_HISTORY_INPUT_CHECK_20261107.md'}
    started = time.time()
    for demo_id in EVAL_DEMOS:
        with h5py.File(DATA, 'r') as f:
            group = f[f'data/demo_{demo_id}']; initial = group['states'][0]; xml = group.attrs['model_file']
        env = OffScreenRenderEnv(bddl_file_name=str(LIBERO_PKG / 'bddl_files/libero_90' / (TASK + '.bddl')),
                                 camera_heights=128, camera_widths=128, ignore_done=True, horizon=1000, control_freq=20)
        env.seed(20261031 + demo_id); env.reset()
        xml, _ = relocate_xml(xml, Path(robosuite.__file__).parent, LIBERO_PKG / 'assets')
        env.reset_from_xml_string(xml); env.sim.reset(); obs = env.set_init_state(initial)
        if np.max(np.abs(env.get_sim_state() - initial)) >= 1e-12 or env.check_success():
            raise ValueError('initial state differs')
        ee_buf, grip_buf = [np.asarray(obs['robot0_eef_pos'])], [np.asarray(obs['robot0_gripper_qpos'])]
        if trace:
            m = env.sim.model
            body = {k: next(i for i in range(m.nbody) if k in (m.body_id2name(i) or '') and (m.body_id2name(i) or '').endswith('_main'))
                    for k in ('black_bowl', 'plate')}
            log = {'bowl': [], 'plate': [], 'eef': [], 'finger': [], 'gripper_cmd': []}
            def record(cmd):
                log['bowl'].append(env.sim.data.body_xpos[body['black_bowl']].copy())
                log['plate'].append(env.sim.data.body_xpos[body['plate']].copy())
                log['eef'].append(ee_buf[-1]); log['finger'].append(grip_buf[-1]); log['gripper_cmd'].append(cmd)
            record(0.0)
        frames = [Image.fromarray(obs['agentview_image'][::-1].copy())]
        ticks, calls, success, gripper_cmds = 0, 0, False, []
        while ticks < 400 and calls < 100:
            proprio = np.concatenate((obs['robot0_joint_pos'], obs['robot0_gripper_qpos']))
            features = torch.from_numpy(proprio_features(proprio, normalizer)[None]).cuda()
            raw_h = history_rows(np.array(ee_buf), np.array(grip_buf), len(ee_buf) - 1)
            hist = torch.from_numpy(((raw_h - hmean) / hstd).astype(np.float32)[None]).cuda()
            with torch.inference_mode():
                visual = vision(pixel_values=prepare_pixels(obs['agentview_image']).cuda()).last_hidden_state
                visual = visual.half().float()                 # 与训练时 fp16 特征一致
                context = model.context_full(visual, language, lmask, features, hist)
                s = 1101 + demo_id * 1000 + calls; torch.manual_seed(s); torch.cuda.manual_seed_all(s)
                commands = decode_actions(model.sample(context)[0].cpu().numpy(), normalizer)
            calls += 1
            for action in commands[:min(4, 400 - ticks)]:
                obs, reward, done, info = env.step(action.copy()); ticks += 1
                ee_buf.append(np.asarray(obs['robot0_eef_pos'])); grip_buf.append(np.asarray(obs['robot0_gripper_qpos']))
                gripper_cmds.append(float(action[6]))
                if trace:
                    record(float(action[6]))
                success = bool(env.check_success())
                if success:
                    break
            frames.append(Image.fromarray(obs['agentview_image'][::-1].copy()))
            if success:
                break
        signs = np.sign(np.array(gripper_cmds)); signs = signs[signs != 0]
        episode = {'demo_id': demo_id, 'success': success, 'ticks': ticks, 'calls': calls,
                   'gripper_switches': int((signs[1:] != signs[:-1]).sum()) if len(signs) > 1 else 0,
                   'final_eef_m': ee_buf[-1].tolist()}
        frames[0].save(out / f'demo_{demo_id}.gif', save_all=True, append_images=frames[1:], duration=200, loop=0)
        if trace:
            np.savez_compressed(out / f'trace_{demo_id}.npz', **{k: np.array(v, np.float32) for k, v in log.items()})
        report['episodes'].append(episode); env.close()
        print('EPISODE', variant, json.dumps(episode), round(time.time() - started), 's', flush=True)
    n = sum(e['success'] for e in report['episodes'])
    report.update(successes=n, trials=len(EVAL_DEMOS), elapsed_seconds=time.time() - started,
                  mean_gripper_switches=float(np.mean([e['gripper_switches'] for e in report['episodes']])))
    write(out / 'report.json', report); print('EVALUATED', variant, n, '/', len(EVAL_DEMOS), flush=True)


def summary():
    rows = {}
    for v in ('A', 'B'):
        t = json.loads((OUT / v / 'train_report.json').read_text())
        e = json.loads((OUT / v / 'rollouts/report.json').read_text())
        rows[v] = {'dev_mse': t['metrics']['development']['motion6_mse'], 'train_mse': t['metrics']['train']['motion6_mse'],
                   'successes': e['successes'], 'trials': e['trials'], 'mean_gripper_switches': e['mean_gripper_switches'],
                   'per_demo': {x['demo_id']: x['success'] for x in e['episodes']}}
    diff = rows['B']['successes'] - rows['A']['successes']
    rows['B_minus_A_successes'] = diff
    rows['verdict'] = 'clearly_better' if diff >= 5 else ('unclear' if diff >= 1 else 'no_help')
    write(OUT / 'summary.json', rows); print(json.dumps(rows, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    {'encode': encode, 'summary': summary}.get(mode, lambda: None)()
    if mode == 'train':
        train(sys.argv[2])
    elif mode == 'train-long':                 # train-long A 16384 8192 -> reports/.../A_long/
        train(sys.argv[2], updates=int(sys.argv[3]), run=sys.argv[2] + '_long', checkpoints={int(x) for x in sys.argv[4:]})
    elif mode == 'trace-run':                  # trace-run A A_long policy_8192.pt rollouts_trace_8192
        evaluate(sys.argv[2], tag=sys.argv[5], trace=True, run=sys.argv[3], policy=sys.argv[4])
    elif mode == 'trace':                      # 重跑同样的 25 个回合并记录物体位置，不覆盖原评测
        evaluate(sys.argv[2], tag='rollouts_trace', trace=True)
    elif mode == 'eval':
        evaluate(sys.argv[2])
