"""10 个 LIBERO-90 任务一起训练的试跑：沿用单任务 20/25 的配方，只把 1 个任务换成 10 个任务。

- 冻结 DINOv2 ViT-L/14 + 冻结 CLIP 文本 + 8 层 Adapter + x0 DDPM 动作头（与 libero_native_grasp_v1 相同）。
- 所有画面在作业开始时编码一次，fp16 存在显卡上（约 36.5 GiB，A40 有 45 GiB）。
- batch 16，Adam，学习率 1e-4，seed 42，每步随机数 seed(420001+i)，与单任务检查相同。
- 在 30000/60000/90000/120000 次更新各存一份 policy_<n>.pt；每 5000 次存 latest.pt 用于续训。
- 不做仿真评测；评测在本机用 evaluate_suite.py。

集群：python train_suite.py --root /projects/Zeroshot --output /projects/Zeroshot/runs/libero-suite-pilot-<JOB>
续训：python train_suite.py --root /projects/Zeroshot --output <已有的 run 文件夹> --resume
本机小测：python train_suite.py --root <项目> --output <reports 下的新文件夹> --smoke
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
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE / 'vendor')]
UPDATES = 120000
CHECKPOINTS = (30000, 60000, 90000, 120000)
RESUME_EVERY = 5000
BATCH = 16


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def seed(value):
    import numpy as np
    import torch
    np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)


def admit(root, smoke):
    import numpy as np
    from frozen_encoders import check_assets
    if not smoke:
        for line in (HERE / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            if sha(HERE / name) != digest:
                raise ValueError('包内文件被改动: ' + name)
    p = read(HERE / 'protocol.json'); receipt = read(HERE / 'inputs_receipt.json')
    for name, key in (('inputs.npz', 'inputs_sha256'), ('normalizer.json', 'normalizer_sha256'), ('tasks.json', 'tasks_sha256')):
        if sha(HERE / name) != receipt[key]:
            raise ValueError('数据文件与收据不符: ' + name)
    with np.load(HERE / 'inputs.npz', allow_pickle=False) as z:
        n = receipt['frames']
        if (z['images'].shape != (n, 128, 128, 3) or z['proprio'].shape != (n, 9) or z['targets'].shape != (n, 16, 7)
                or set(np.unique(z['task_id'])) != set(range(10)) or z['input_ids'].shape[0] != 10):
            raise ValueError('数据形状不符')
        if not np.isfinite(z['proprio']).all() or not np.isfinite(z['targets']).all() or not np.all(z['mask'].sum(axis=(1, 2)) > 0):
            raise ValueError('数据含非有限值或空目标')
    dino = root / p['dino_assets']; clip = root / p['clip_assets']
    if smoke:
        dino = Path(p['local_dino_assets']) if not dino.is_dir() else dino
        clip = Path(p['local_clip_assets']) if not clip.is_dir() else clip
    weights = check_assets(dino, clip, receipt)
    return {'passed': True, 'dino_assets': str(dino), 'clip_assets': str(clip), 'frames': receipt['frames']}, weights


def encode_all(images, input_ids, attention_mask, dino_assets, text_state, log):
    """CLIP 文本 10 条指令；DINO 全部画面，fp16 存在显卡上。"""
    import torch
    from transformers import CLIPTextModel, CLIPTextConfig
    from frozen_encoders import restore_text
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from native_data import prepare_pixels
    config = CLIPTextConfig.from_dict(read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text = restore_text(CLIPTextModel(config), text_state).cuda().requires_grad_(False).eval()
    with torch.no_grad():
        language = text(input_ids=torch.as_tensor(input_ids, device='cuda'),
                        attention_mask=torch.as_tensor(attention_mask, device='cuda')).last_hidden_state.detach()
    del text; torch.cuda.empty_cache()
    try:
        bank = torch.empty((len(images), 257, 1024), device='cuda', dtype=torch.float16)
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError('显存放不下全部画面特征（需要约 %.1f GiB）' % (len(images) * 257 * 1024 * 2 / 1024 ** 3)) from e
    vision = FrozenDinoVision(dino_config(dino_assets)).cuda().requires_grad_(False).eval()
    started = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(images), 32):
            value = vision(pixel_values=prepare_pixels(images[start:start + 32]).cuda()).last_hidden_state
            bank[start:start + len(value)].copy_(value.half())
            if (start // 32) % 200 == 0:
                log('ENCODING %d / %d  %.0f s' % (start + len(value), len(images), time.monotonic() - started))
    del vision; torch.cuda.empty_cache()
    return bank, language


def save_policy(path, model, p, normalizer, language, language_mask, tasks, update):
    import torch
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({'format': 'libero90-suite-pilot-policy-v1', 'action_contract': 'native_osc_pose7_close_positive_20hz_v1',
                'target_supervised': True, 'zero_shot': False, 'update': update, 'state': state,
                'model_config': p['model'], 'normalizer': normalizer, 'language': language.detach().cpu(),
                'attention_mask': language_mask.detach().cpu(), 'tasks': tasks,
                'inputs_sha256': read(HERE / 'inputs_receipt.json')['inputs_sha256']}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('/projects/Zeroshot')); ap.add_argument('--output', type=Path)
    ap.add_argument('--check-only', action='store_true'); ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='本机小测：每个任务取 120 帧，训练 200 次')
    ap.add_argument('--max-seconds', type=float, default=10.5 * 3600)
    args = ap.parse_args(); root = args.root.resolve()
    admission, text_state = admit(root, args.smoke)
    if args.check_only:
        print('LIBERO_SUITE_PILOT_ADMISSION', json.dumps(admission), flush=True); return
    import numpy as np
    import torch
    from native_policy import NativeActionPolicy
    out = args.output.resolve()
    if args.smoke:
        updates, checkpoints, resume_every = 200, (100, 200), 100
        if not out.is_relative_to(root / 'reports'):
            raise ValueError('小测输出必须在项目 reports 下')
    else:
        updates, checkpoints, resume_every = UPDATES, CHECKPOINTS, RESUME_EVERY
        if not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('正式训练必须在 Slurm 分配的节点上运行')
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != 'NVIDIA A40':
            raise RuntimeError('需要 A40')
        if out.parent != (root / 'runs').resolve() or not out.name.startswith('libero-suite-pilot-'):
            raise ValueError('输出必须是 runs/libero-suite-pilot-<JOB>')
    if args.resume:
        if not (out / 'latest.pt').is_file():
            raise FileNotFoundError('续训需要已有的 latest.pt')
    else:
        out.mkdir(parents=True, exist_ok=False)
    log_file = (out / 'console_progress.log').open('a', encoding='utf-8')

    def log(msg):
        print(msg, flush=True); log_file.write(msg + '\n'); log_file.flush()

    started = time.monotonic(); stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    p = read(HERE / 'protocol.json'); normalizer = read(HERE / 'normalizer.json'); tasks = read(HERE / 'tasks.json')
    with np.load(HERE / 'inputs.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in ('images', 'proprio', 'targets', 'mask', 'task_id', 'input_ids', 'attention_mask')}
    if args.smoke:
        keep = np.concatenate([np.flatnonzero(a['task_id'] == t)[::max(1, (a['task_id'] == t).sum() // 120)][:120] for t in range(10)])
        a = {k: (v[keep] if k not in ('input_ids', 'attention_mask') else v) for k, v in a.items()}
    n = len(a['task_id'])
    plan = np.random.default_rng(42).choice(n, size=(updates, BATCH), replace=True)
    write(out / ('admission_resume.json' if args.resume else 'admission.json'), admission)
    torch.cuda.reset_peak_memory_stats()
    log('LOADED %d frames, %d updates planned' % (n, updates))
    bank, language = encode_all(a['images'], a['input_ids'], a['attention_mask'], admission['dino_assets'], text_state, log)
    del text_state, a['images']
    encode_seconds = time.monotonic() - started
    log('ENCODED in %.0f s, GPU reserved %.1f GiB' % (encode_seconds, torch.cuda.memory_reserved() / 1024 ** 3))
    state = torch.from_numpy(a['proprio']).cuda(); target = torch.from_numpy(a['targets']).cuda()
    valid = torch.from_numpy(a['mask']).cuda(); task_id = torch.from_numpy(a['task_id'].astype(np.int64)).cuda()
    language_mask = torch.from_numpy(a['attention_mask']).cuda()
    seed(42); model = NativeActionPolicy(p['model']).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    completed = 0
    if args.resume:
        ck = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        if ck['plan_sha256'] != hashlib.sha256(plan.tobytes()).hexdigest():
            raise ValueError('续训的批次计划不同')
        model.load_state_dict(ck['state']); optimizer.load_state_dict(ck['optimizer']); completed = ck['update']
        log('RESUMED at update %d' % completed)

    def save_latest():
        tmp = out / 'latest.pt.tmp'
        torch.save({'update': completed, 'state': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'plan_sha256': hashlib.sha256(plan.tobytes()).hexdigest()}, tmp)
        tmp.replace(out / 'latest.pt')

    loop_started = time.monotonic(); losses = []
    with (out / 'updates.jsonl').open('a', encoding='utf-8') as ulog:
        for i in range(completed, updates):
            if stopped or time.monotonic() - started > args.max_seconds:
                save_latest()
                log('STOPPED at update %d (signal or time cap); resume with --resume' % completed)
                write(out / 'report.json', {'execution_complete': False, 'optimizer_updates': completed,
                                            'elapsed_seconds': time.monotonic() - started})
                sys.exit(3)
            model.train(); seed(420001 + i); ix = torch.as_tensor(plan[i], device='cuda')
            ctx = model.context(bank[ix].float(), language[task_id[ix]], language_mask[task_id[ix]], state[ix])
            loss = model.loss(target[ix], valid[ix], ctx)
            if not torch.isfinite(loss):
                raise FloatingPointError('损失出现非有限值')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
            completed = i + 1; losses.append(float(loss.detach()))
            if completed % 100 == 0:
                ulog.write(json.dumps({'update': completed, 'loss_mean_last100': float(np.mean(losses[-100:]))}) + '\n')
            if completed % 1000 == 0 or completed in (1, 10):
                ulog.flush()
                rate = (time.monotonic() - loop_started) / max(1, len(losses))
                log('UPDATE %d loss_last1000 %.4f  %.3f s/update  elapsed %.0f s' % (
                    completed, float(np.mean(losses[-1000:])), rate, time.monotonic() - started))
            if completed in checkpoints:
                save_policy(out / ('policy_%d.pt' % completed), model, p, normalizer, language, language_mask, tasks, completed)
                log('SAVED policy_%d.pt' % completed)
            if completed % resume_every == 0:
                save_latest()
    report = {'execution_complete': True, 'optimizer_updates': completed, 'frames': n, 'batch': BATCH,
              'encode_seconds': encode_seconds, 'seconds_per_update': (time.monotonic() - loop_started) / max(1, len(losses)),
              'elapsed_seconds': time.monotonic() - started, 'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024 ** 3,
              'checkpoints': ['policy_%d.pt' % c for c in checkpoints], 'smoke': args.smoke,
              'policies_sha256': {('policy_%d.pt' % c): sha(out / ('policy_%d.pt' % c)) for c in checkpoints}}
    write(out / 'report.json', report)
    log('LIBERO_SUITE_PILOT_COMPLETE ' + json.dumps(report))


if __name__ == '__main__':
    main()
