"""One real OXE dataset, trained on its own (separate fit); cross-dataset tests happen later locally.

计划 docs/SEPARATE_FIT_CROSS_PLAN_20261103.md。模型与 viola_native_v1 相同，只换数据：
标签是未来 0.2..3.2 秒末端位移 + 闭合=1 夹爪；本体输入全为 0（各机器人状态不可比）。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATASETS = ('bridge', 'fractal', 'bc_z', 'language_table', 'fanuc')


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, v): Path(p).write_text(json.dumps(v, indent=2, allow_nan=False) + '\n', encoding='utf-8')
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 ** 2), b''): h.update(data)
    return h.hexdigest()
def state_copy(model): return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
def state_sha(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def seed(value):
    import numpy as np
    import torch
    np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)


def check_sums(folder):
    for line in (folder / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha(folder / name) != digest: raise ValueError('Package changed: ' + str(folder / name))


def admit(root, dataset, *, assets=True, dino_assets=None, clip_assets=None):
    import numpy as np
    import torch
    import transformers
    from native_policy import NativeActionPolicy  # noqa: F401  import check
    from frozen_encoders import check_assets
    if dataset not in DATASETS: raise ValueError('Unknown dataset ' + dataset)
    data = HERE / 'data' / dataset
    check_sums(HERE); check_sums(data)
    p = read(HERE / 'protocol.json'); binding = read(data / 'inputs_receipt.json')
    for name, key in [('inputs.npz', 'inputs_sha256'), ('plan.npz', 'plan_sha256'), ('normalizer.json', 'normalizer_sha256')]:
        if sha(data / name) != binding[key]: raise ValueError('Bound dataset changed: ' + name)
    with np.load(data / 'inputs.npz', allow_pickle=False) as z, np.load(data / 'plan.npz', allow_pickle=False) as plan:
        frames = binding['train_frames'] + binding['heldout_frames']
        split, episode = z['split'], z['episode_id']
        if (len(z['images']) != frames or z['images'].shape[1:] != (128, 128, 3) or z['targets'].shape != (frames, 16, 7)
                or int((split == 0).sum()) != binding['train_frames'] or set(episode[split == 0]) & set(episode[split == 1])
                or z['input_ids'].shape[0] != binding['unique_texts'] or not np.isfinite(z['targets']).all()
                # 只查训练帧在 [-1,1] 内；留出帧不参与训练，可能略超训练范围（指标用 raw_targets 算）
                or np.abs(z['targets'][split == 0]).max() > 1 + 1e-5 or plan['batches'].shape != (p['training_updates'], 16)
                or not np.all(split[plan['batches']] == 0)):
            raise ValueError('Fixed partition/targets/plan differ')
    storage = {'checked': False, 'scope': 'Cluster du + filesystem space; Windows preparation has no cluster quota view'}
    if os.name == 'posix':
        used = int(subprocess.check_output(['du', '-sB1', str(root)], text=True).split()[0]); reserve = 8 * 1024 ** 3
        free = shutil.disk_usage(root).free
        storage.update(checked=True, project_bytes_estimate=used, filesystem_free_bytes=free, reserve_bytes=reserve)
        if used + reserve >= 200_000_000_000 or free < reserve: raise RuntimeError('Need 8GiB output reserve; no automatic cleanup')
    dino = Path(dino_assets) if dino_assets is not None else root / p['dino_assets']
    clip = Path(clip_assets) if clip_assets is not None else root / p['clip_assets']
    weights = check_assets(dino, clip, binding) if assets else None
    return {'passed': True, 'dataset': dataset, 'numpy': np.__version__, 'torch': str(torch.__version__),
            'transformers': transformers.__version__, 'assets_verified': assets, 'storage': storage,
            'dino_assets': str(dino), 'clip_assets': str(clip), 'libero_data_used': False,
            'formal_matrix_admitted': False, 'training_updates': 0}, weights


def predictions(model, visual, language, mask, text, ids):
    import torch
    import numpy as np
    model.eval(); draws = []; zero = torch.zeros((16, 9), device='cuda')
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for value in (1101, 1102, 1103):
            seed(value); parts = []
            for start in range(0, len(ids), 16):
                ix = torch.as_tensor(ids[start:start + 16], device='cuda')
                ctx = model.context(visual[ix], language[text[ix]], mask[text[ix]], zero[:len(ix)])
                parts.append(model.sample(ctx).cpu().numpy())
            draws.append(np.concatenate(parts))
    return np.stack(draws)


def summarize(prediction, raw_target, normalizer):
    import numpy as np
    from separate_fit_data import decode_targets, endpoint_metrics
    decoded = decode_targets(prediction, normalizer)
    m = endpoint_metrics(decoded, raw_target, normalizer['train_target_mean'])
    closed = np.asarray(raw_target)[..., 6] > .5
    m['gripper_accuracy'] = float(((decoded[..., 6] > .5) == closed[None]).mean()) if np.asarray(normalizer['scale'])[6] > 0 else None
    m['scope'] = 'Offline in-dataset only; no task success, no checkpoint selection'
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True, choices=DATASETS)
    ap.add_argument('--root', type=Path, default=Path('/projects/Zeroshot'))
    ap.add_argument('--output', type=Path); ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--dino-assets', type=Path); ap.add_argument('--clip-assets', type=Path); args = ap.parse_args()
    root = args.root.resolve(); name = args.dataset
    admission, text_state = admit(root, name, dino_assets=args.dino_assets, clip_assets=args.clip_assets)
    if args.check_only: print('SEPARATE_FIT_ADMISSION', json.dumps(admission), flush=True); return
    if not os.environ.get('SLURM_JOB_ID') or args.output is None: raise ValueError('Manual allocated submission required')
    out = args.output.resolve()
    if out.parent != (root / 'runs').resolve() or not out.name.startswith(f'separate-fit-{name}-'):
        raise ValueError('Fresh dedicated output required')
    import torch
    import numpy as np
    from native_policy import NativeActionPolicy
    from frozen_encoders import encode
    if str(torch.__version__) != '2.5.1+cu118' or not torch.cuda.is_available() or torch.cuda.get_device_name() != 'NVIDIA A40':
        raise RuntimeError('Expected project Torch2.5.1+cu118/A40')
    out.mkdir(exist_ok=False); write(out / 'admission.json', admission); started = time.monotonic(); stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    def hard_stop(signum, frame): raise TimeoutError('3300s total encoding/training/verification cap')
    signal.signal(signal.SIGUSR1, stop); signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGALRM, hard_stop); signal.alarm(3300)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    data = HERE / 'data' / name
    p = read(HERE / 'protocol.json'); normalizer = read(data / 'normalizer.json')
    with np.load(data / 'inputs.npz', allow_pickle=False) as z: a = {k: z[k].copy() for k in z.files}
    with np.load(data / 'plan.npz', allow_pickle=False) as z: batches = z['batches'].copy()
    updates = p['training_updates']
    report = {'execution_complete': False, 'dataset': name, 'libero_data_used': False, 'formal_matrix_admitted': False,
              'optimizer_updates': 0, 'encoder_updates': 0, 'proprio_inputs': 'all zero', 'errors': []}
    model = None; optimizer = None; history = []; completed = 0
    def save():
        temporary = out / 'latest.pt.tmp'
        torch.save({'format': 'separate-fit-training-state-v1', 'dataset': name, 'update': completed,
                    'state': state_copy(model), 'optimizer': optimizer.state_dict(), 'history': history,
                    'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(), 'numpy_rng': np.random.get_state(),
                    'protocol': p, 'plan_sha256': sha(data / 'plan.npz')}, temporary)
        temporary.replace(out / 'latest.pt')
    try:
        torch.cuda.reset_peak_memory_stats()
        def progress(done, total):
            if stopped: raise TimeoutError('Stop signal during encoding')
            if done % 2000 == 0 or done == total: print('SEPARATE_FIT_ENCODING', done, '/', total, flush=True)
        visual, language = encode(a['images'], a['input_ids'], a['attention_mask'], admission['dino_assets'], text_state, progress=progress)
        del text_state
        report['new_frames_encoded'] = len(visual); report['encoding_seconds'] = time.monotonic() - started
        target = torch.from_numpy(a['targets']).cuda(); valid = torch.from_numpy(a['mask']).cuda()
        language_mask = torch.from_numpy(a['attention_mask']).cuda(); text = torch.from_numpy(a['text_index'].astype(np.int64)).cuda()
        zero = torch.zeros((16, 9), device='cuda')
        seed(42); model = NativeActionPolicy(p['model']).cuda(); optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
        initial = state_sha(state_copy(model))
        with (out / 'updates.jsonl').open('x') as log:
            for i in range(updates):
                if stopped:
                    if completed: save()
                    raise TimeoutError('Stop signal at update boundary; no automatic continuation')
                model.train(); seed(420001 + i); ix = torch.as_tensor(batches[i], device='cuda')
                ctx = model.context(visual[ix], language[text[ix]], language_mask[text[ix]], zero)
                loss = model.loss(target[ix], valid[ix], ctx)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step(); completed = i + 1
                row = {'update': completed, 'loss': float(loss.detach()), 'gradient_norm': float(norm), 'lr': 1e-4}
                history.append(row); log.write(json.dumps(row) + '\n')
                if completed % 512 == 0: save()
                if i < 2 or completed % 512 == 0: log.flush(); print('SEPARATE_FIT_UPDATE', json.dumps(row), flush=True)
        roles = {r: np.flatnonzero(a['split'] == k)[np.linspace(0, int((a['split'] == k).sum()) - 1, 128).astype(int)]
                 for r, k in (('train', 0), ('heldout', 1))}
        saved = {}; metrics = {}
        for role, ids in roles.items():
            pred = predictions(model, visual, language, language_mask, text, ids)
            saved[role + '_predictions'] = pred; saved[role + '_targets'] = a['raw_targets'][ids]; saved[role + '_indices'] = ids
            metrics[role] = summarize(pred, a['raw_targets'][ids], normalizer)
        np.savez_compressed(out / 'predictions.npz', **saved)
        payload = {'format': 'separate-fit-policy-v1', 'dataset': name, 'update': updates, 'libero_data_used': False,
                   'formal_matrix_admitted': False, 'state': state_copy(model), 'model_config': p['model'],
                   'normalizer': normalizer, 'label': p['label'], 'inputs_sha256': sha(data / 'inputs.npz'), 'protocol': p,
                   'encoder_identity': {'text_parameters_sha256': read(data / 'inputs_receipt.json')['text_parameters_sha256'],
                                        'dino_revision': '47b73eefe95e8d44ec3623f8890bd894b6ea2d6c'}}
        torch.save(payload, out / 'policy.pt')
        loaded = torch.load(out / 'policy.pt', map_location='cpu', weights_only=False)
        if state_sha(loaded['state']) != state_sha(payload['state']): raise ValueError('Full policy readback differs')
        report.update(execution_complete=True, optimizer_updates=updates, initial_state_sha256=initial,
                      final_state_sha256=state_sha(payload['state']), policy_sha256=sha(out / 'policy.pt'), metrics=metrics,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3, elapsed_seconds=time.monotonic() - started,
                      elapsed_scope='After CPU admission; includes loading/encoding/training/offline sampling; before final verifier/ZIP')
        write(out / 'report.json', report)
        from verify import verify
        write(out / 'verification.json', verify(out))
        print('SEPARATE_FIT_COMPLETE', json.dumps(report), flush=True)
    except BaseException as e:
        # An asynchronous timeout may interrupt optimizer.step; retain the last
        # atomic checkpoint, never label a partly applied step as complete.
        report.update(optimizer_updates=completed, error=type(e).__name__ + ': ' + str(e), elapsed_seconds=time.monotonic() - started)
        write(out / 'report.json', report); raise
    finally: signal.alarm(0)


if __name__ == '__main__': main()
