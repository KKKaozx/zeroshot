"""训练研究（措辞研究 + 碗条件）的训练程序。LIBERO 目标域监督，不是零样本。
由 libero_ten_seeds_v1/train_four_conditions.py 改成，网络、优化器、训练量、随机数都不变，只改两处：
  1. 措辞研究的四套：指令在"原指令 + 该套的 5 句"里均匀随机选（同一种子下，四套选到的画面和第几句都相同）；
  2. bowl_less / stove_more：只用原指令，改变某些任务的画面被抽到的机会（protocol.json 的 sampling_weights）。
集群：python train_study.py --root /projects/Zeroshot --chunk <K> --output-root /projects/Zeroshot/runs/libero-training-study-v1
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
BATCH = 16
RESUME_EVERY = 5000
WORDING = ('exclusive_same', 'exclusive_own', 'shared_same', 'shared_own')
WEIGHTED = ('bowl_less', 'stove_more')
CONDITIONS = WORDING + WEIGHTED + ('none',)   # none 只用来和旧程序核对


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')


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


def admit(root, run, smoke):
    import numpy as np
    from frozen_encoders import check_assets
    if not smoke:
        for line in (HERE / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            if sha(HERE / name) != digest:
                raise ValueError('包内文件被改动: ' + name)
    p = read(HERE / 'protocol.json'); receipt = read(HERE / 'inputs_receipt.json')
    suite = run['suite']; r = receipt['suites'][suite]
    for name, key in (('inputs_%s.npz', 'inputs_sha256'), ('normalizer_%s.json', 'normalizer_sha256'), ('tasks_%s.json', 'tasks_sha256')):
        if sha(HERE / (name % suite)) != r[key]:
            raise ValueError('数据文件与收据不符: ' + name % suite)
    tasks = read(HERE / ('tasks_%s.json' % suite))
    with np.load(HERE / ('inputs_%s.npz' % suite), allow_pickle=False) as z:
        n = r['frames']
        if (z['images'].shape != (n, 128, 128, 3) or z['proprio'].shape != (n, 9) or z['targets'].shape != (n, 16, 7)
                or set(np.unique(z['task_id'])) != set(range(10)) or z['text_input_ids'].shape[0] != len(tasks['texts'])):
            raise ValueError('数据形状不符')
        if not np.isfinite(z['proprio']).all() or not np.isfinite(z['targets']).all() or not np.all(z['mask'].sum(axis=(1, 2)) > 0):
            raise ValueError('数据含非有限值或空目标')
        if not np.all(np.isin(z['hold_gripper'], (-1.0, 1.0))):
            raise ValueError('夹爪保持命令不是 ±1')
    for t in tasks['tasks']:
        if len(t['paraphrase_texts']) != 5 or not t['donor_texts'] or t['original_text'] in t['donor_texts']:
            raise ValueError('语言表异常: ' + t['task'])
    if sha(HERE / 'wording_texts.json') != receipt['wording_texts_sha256']:
        raise ValueError('训练句子与收据不符')
    dino = root / p['dino_assets']; clip = root / p['clip_assets']
    if smoke:
        dino = Path(p['local_dino_assets']) if not dino.is_dir() else dino
        clip = Path(p['local_clip_assets']) if not clip.is_dir() else clip
    weights = check_assets(dino, clip, receipt)
    return {'passed': True, 'run': run, 'dino_assets': str(dino), 'clip_assets': str(clip), 'frames': r['frames']}, weights


def encode_text(input_ids, attention_mask, text_state):
    import torch
    from transformers import CLIPTextModel, CLIPTextConfig
    from frozen_encoders import restore_text
    config = CLIPTextConfig.from_dict(read(HERE / 'text_config.json')); config._attn_implementation = 'eager'
    text = restore_text(CLIPTextModel(config), text_state).cuda().requires_grad_(False).eval()
    with torch.no_grad():
        language = text(input_ids=torch.as_tensor(input_ids, device='cuda'),
                        attention_mask=torch.as_tensor(attention_mask, device='cuda')).last_hidden_state.detach()
    del text; torch.cuda.empty_cache()
    return language


def encode_bank(images, vision, log):
    import torch
    from native_data import prepare_pixels
    try:
        bank = torch.empty((len(images), 257, 1024), device='cuda', dtype=torch.float16)
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError('显存放不下全部画面特征（需要约 %.1f GiB）' % (len(images) * 257 * 1024 * 2 / 1024 ** 3)) from e
    started = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(images), 32):
            value = vision(pixel_values=prepare_pixels(images[start:start + 32]).cuda()).last_hidden_state
            bank[start:start + len(value)].copy_(value.half())
            if (start // 32) % 200 == 0:
                log('ENCODING %d / %d  %.0f s' % (start + len(value), len(images), time.monotonic() - started))
    return bank


def make_plan(n, updates, run_seed):
    """和旧程序完全相同的随机数（u_cf、u_donor 不用，但保留，这样 index 和 para 与旧模型一致）。"""
    import numpy as np
    rng = np.random.default_rng(run_seed)
    index = rng.choice(n, size=(updates, BATCH), replace=True)
    rng.random((updates, BATCH))
    para = rng.integers(0, 6, (updates, BATCH))       # 0 = 原指令，1-5 = 5 条训练句
    return index, para


def reweight(index, task_of_frame, weights, run_seed):
    """把均匀抽样改成按任务加权，同时尽量少换：每个画面的新概率 q 与旧概率 p=1/n 相比，
    以 min(1, q/p) 的概率保留原来抽到的画面；没保留的，从 q 比 p 多出来的部分里重抽。结果的分布正好是 q。"""
    import numpy as np
    n = len(task_of_frame); q = np.asarray(weights, float)[task_of_frame]; q /= q.sum(); p = 1. / n
    rng = np.random.default_rng([run_seed, 20261226])
    drop = rng.random(index.shape) >= np.minimum(1., q / p)[index]
    extra = np.maximum(q - p, 0.); extra /= extra.sum()
    out = index.copy(); out[drop] = rng.choice(n, size=int(drop.sum()), replace=True, p=extra)
    return out


def save_policy(path, model, p, run, normalizer, language, language_mask, tasks, update, originals, sentences):
    import torch
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({'format': 'libero-four-conditions-policy-v1', 'training_sentences': sentences,
                'sampling_weights': p['sampling_weights'].get(run['condition']), 'action_contract': 'native_osc_pose7_close_positive_20hz_v1',
                'target_supervised': True, 'zero_shot': False, 'update': update, 'run': run, 'state': state,
                'model_config': p['model'], 'normalizer': normalizer,
                'language': language[originals].detach().cpu(), 'attention_mask': language_mask[originals].detach().cpu(),
                'tasks': tasks['tasks'], 'inputs_sha256': read(HERE / 'inputs_receipt.json')['suites'][run['suite']]['inputs_sha256']}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('/projects/Zeroshot'))
    ap.add_argument('--output-root', type=Path, help='每次运行的结果放在 <output-root>/<运行名>/')
    ap.add_argument('--chunk', type=int, help='chunks.json 里的下标：一个作业依次跑这一组运行（同一套件）')
    ap.add_argument('--runs', type=int, nargs='*', help='直接给 runs.json 下标（同一套件；本机小测用）')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='本机小测：每个任务取 40 帧，每次运行训练 60 次')
    ap.add_argument('--online', action='store_true', help='小测时强制部分现场编码（正式运行由 protocol 决定）')
    ap.add_argument('--bank-frames', type=int, help='小测时放显卡的帧数（配合 --online）')
    ap.add_argument('--max-seconds', type=float, default=10.5 * 3600)
    args = ap.parse_args(); root = args.root.resolve()
    p = read(HERE / 'protocol.json'); runs = read(HERE / 'runs.json')['runs']
    if args.chunk is not None:
        chunk = read(HERE / 'chunks.json')['chunks'][args.chunk]
        if chunk['index'] != args.chunk:
            raise ValueError('chunks.json 异常')
        run_ids = chunk['runs']
    else:
        run_ids = args.runs or []
    selected = [runs[i] for i in run_ids]
    if not selected or any(r['index'] != i or r['condition'] not in CONDITIONS for r, i in zip(selected, run_ids)):
        raise ValueError('runs.json 异常或没有给出运行')
    suite = selected[0]['suite']
    if any(r['suite'] != suite for r in selected):
        raise ValueError('一个作业里的运行必须是同一个套件')
    wording = selected[0]['condition'] in WORDING
    if any((r['condition'] in WORDING) != wording for r in selected):
        raise ValueError('一个作业里不能混用两种指令表')
    admission, text_state = admit(root, selected[0], args.smoke)
    if args.check_only:
        print('TRAINING_STUDY_ADMISSION', json.dumps(dict(admission, runs=[r['name'] for r in selected])), flush=True); return
    import numpy as np
    import torch
    from native_policy import NativeActionPolicy
    from native_data import prepare_pixels
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    online = suite in p['online_encoding_suites'] or args.online
    base = args.output_root.resolve()
    if args.smoke:
        updates, resume_every = 60, 30
        if not base.is_relative_to(root / 'reports'):
            raise ValueError('小测输出必须在项目 reports 下')
    else:
        updates, resume_every = p['updates'][suite], RESUME_EVERY
        if not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('正式训练必须在 Slurm 分配的节点上运行')
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != 'NVIDIA A40':
            raise RuntimeError('需要 A40')
        if base != (root / 'runs' / p['output_folder']).resolve():
            raise ValueError('输出必须是 runs/' + p['output_folder'])
    todo = []
    for r in selected:
        rep = base / r['name'] / 'report.json'
        if rep.is_file() and read(rep).get('execution_complete'):
            print('SKIP %s (already complete)' % r['name'], flush=True)
        else:
            todo.append(r)
    if not todo:
        print('ALL RUNS IN THIS JOB ALREADY COMPLETE', flush=True); return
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
    # ---- 同一套件只加载和编码一次，作业里的几次运行共用 ----
    normalizer = read(HERE / ('normalizer_%s.json' % suite)); tasks = read(HERE / ('tasks_%s.json' % suite))
    with np.load(HERE / ('inputs_%s.npz' % suite), allow_pickle=False) as z:
        a = {k: z[k] for k in ('images', 'proprio', 'targets', 'mask', 'task_id', 'hold_gripper', 'text_input_ids', 'text_attention_mask')}
    if args.smoke:
        keep = np.concatenate([np.flatnonzero(a['task_id'] == t)[::max(1, (a['task_id'] == t).sum() // 40)][:40] for t in range(10)])
        a = {k: (v[keep] if not k.startswith('text_') else v) for k, v in a.items()}
    n = len(a['task_id'])
    if wording:
        words = read(HERE / 'wording_texts.json'); texts = words['texts']; tables = words['sets']
        ids = np.asarray(words['input_ids'], np.int32); ids_mask = np.asarray(words['attention_mask'], np.int32); originals = list(range(10))
    else:                       # 和旧的不增强模型用同一张指令表
        texts = tasks['texts']; ids, ids_mask = a['text_input_ids'], a['text_attention_mask']
        originals = [t['original_text'] for t in tasks['tasks']]; tables = {}
    torch.cuda.reset_peak_memory_stats()
    print('JOB suite %s  runs %s  frames %d  updates per run %d  partly online %s' % (
        suite, [r['name'] for r in todo], n, updates, online), flush=True)
    language = encode_text(ids, ids_mask, text_state)
    language_mask = torch.from_numpy(ids_mask).cuda()
    del text_state
    vision = FrozenDinoVision(dino_config(admission['dino_assets'])).cuda().requires_grad_(False).eval()
    images = a.pop('images')
    if online:
        bank_frames = args.bank_frames if args.smoke and args.bank_frames is not None else p['gpu_bank_frames'].get(suite, 0)
        bank_frames = min(bank_frames, n)
        bank = encode_bank(images[:bank_frames], vision, lambda m: print(m, flush=True)) if bank_frames else None
    else:
        bank_frames = n
        bank = encode_bank(images, vision, lambda m: print(m, flush=True))
        del vision, images; torch.cuda.empty_cache()
    encode_seconds = time.monotonic() - started
    print('ENCODED in %.0f s, GPU reserved %.1f GiB' % (encode_seconds, torch.cuda.memory_reserved() / 1024 ** 3), flush=True)
    state = torch.from_numpy(a['proprio']).cuda(); valid = torch.from_numpy(a['mask']).cuda()
    target = torch.from_numpy(a['targets']).cuda()
    task_np = a['task_id'].astype(np.int64)

    for run in todo:
        condition = run['condition']
        out = base / run['name']
        resume = (out / 'latest.pt').is_file()
        out.mkdir(parents=True, exist_ok=True)
        log_file = (out / 'console_progress.log').open('a', encoding='utf-8')

        def log(msg):
            print(msg, flush=True); log_file.write(msg + '\n'); log_file.flush()
        run_started = time.monotonic()
        index, para = make_plan(n, updates, run['seed']); base_index = index
        if condition in WEIGHTED:
            index = reweight(index, task_np, p['sampling_weights'][condition], run['seed'])
        table = np.asarray(tables[condition]) if wording else np.repeat(np.asarray(originals)[:, None], 6, 1)
        plan_sha = hashlib.sha256(index.tobytes() + para.tobytes() + table.tobytes()).hexdigest()
        plan_stats = {'frames_kept_from_base_plan': float((index == base_index).mean()),
                      'task_share': (np.bincount(task_np[index].ravel(), minlength=10) / index.size).tolist()}
        adm_name = ('admission_resume_%s.json' % os.environ.get('SLURM_JOB_ID', 'local')) if resume else 'admission.json'
        write(out / adm_name, dict(admission, run=run, online_encoding=online, gpu_bank_frames=bank_frames, plan_sha256=plan_sha, plan=plan_stats))
        log('RUN %d %s  suite %s  condition %s  seed %d  frames %d  updates %d' % (
            run['index'], run['name'], suite, condition, run['seed'], n, updates))
        seed(run['seed']); model = NativeActionPolicy(p['model']).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
        completed = 0
        counts = {'samples': 0, 'sentence_choice': [0] * 6}
        if resume:
            ck = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
            if ck['plan_sha256'] != plan_sha:
                raise ValueError('续训的随机数计划不同')
            model.load_state_dict(ck['state']); optimizer.load_state_dict(ck['optimizer']); completed = ck['update']
            counts = ck['counts']
            log('RESUMED at update %d' % completed)

        def save_latest():
            tmp = out / 'latest.pt.tmp'
            torch.save({'update': completed, 'state': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'plan_sha256': plan_sha, 'counts': counts}, tmp)
            tmp.replace(out / 'latest.pt')

        loop_started = time.monotonic(); losses = []
        with (out / 'updates.jsonl').open('a', encoding='utf-8') as ulog:
            for i in range(completed, updates):
                if stopped or time.monotonic() - started > args.max_seconds:
                    save_latest()
                    log('STOPPED at update %d (signal or time cap); resubmit this job to resume' % completed)
                    write(out / 'report.json', {'execution_complete': False, 'optimizer_updates': completed,
                                                'elapsed_seconds': time.monotonic() - run_started})
                    sys.exit(3)
                rows = index[i]; tasks_i = task_np[rows]
                chosen = table[tasks_i, para[i]]
                text_ix = torch.as_tensor(chosen, device='cuda', dtype=torch.long)
                counts['samples'] += BATCH
                if wording:
                    for c in para[i]:
                        counts['sentence_choice'][int(c)] += 1
                ix = torch.as_tensor(rows, device='cuda')
                if online:
                    cached = rows < bank_frames
                    visual = torch.empty((BATCH, 257, 1024), device='cuda')
                    if cached.any():
                        visual[torch.as_tensor(cached, device='cuda')] = bank[torch.as_tensor(rows[cached], device='cuda')].float()
                    if (~cached).any():
                        with torch.no_grad():
                            fresh = vision(pixel_values=prepare_pixels(images[rows[~cached]]).cuda()).last_hidden_state.half().float()
                        visual[torch.as_tensor(~cached, device='cuda')] = fresh
                else:
                    visual = bank[ix].float()
                model.train(); seed(run['seed'] * 10000 + 1 + i)
                ctx = model.context(visual, language[text_ix], language_mask[text_ix], state[ix])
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
                    log('UPDATE %d loss_last1000 %.4f  %.3f s/update  job elapsed %.0f s' % (
                        completed, float(np.mean(losses[-1000:])), rate, time.monotonic() - started))
                if completed % resume_every == 0 and completed < updates:
                    save_latest()
        save_policy(out / 'policy_final.pt', model, p, run, normalizer, language, language_mask, tasks, completed, originals,
                    [[texts[k] for k in row] for row in table.tolist()] if wording else [[texts[k]] for k in originals])
        report = {'execution_complete': True, 'run': run, 'optimizer_updates': completed, 'frames': n, 'batch': BATCH,
                  'online_encoding': online, 'gpu_bank_frames': bank_frames, 'counts': counts, 'plan': plan_stats,
                  'job_encode_seconds': encode_seconds, 'seconds_per_update': (time.monotonic() - loop_started) / max(1, len(losses)),
                  'run_seconds': time.monotonic() - run_started, 'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024 ** 3,
                  'plan_sha256': plan_sha, 'smoke': args.smoke, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                  'policy_sha256': sha(out / 'policy_final.pt')}
        write(out / 'report.json', report)
        if (out / 'latest.pt').exists():
            (out / 'latest.pt').unlink()   # 只用于续训的临时文件；最终模型已存好，删掉省空间（每个约 1.5 GB）
        log('TRAINING_STUDY_COMPLETE ' + json.dumps(report, ensure_ascii=False))
        log_file.close()
        del model, optimizer; torch.cuda.empty_cache()
    print('JOB DONE: %d runs in %.0f s' % (len(todo), time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main()
