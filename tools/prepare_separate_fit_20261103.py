"""第 2 步：为一个数据集做分别训练的输入（计划 docs/SEPARATE_FIT_CROSS_PLAN_20261103.md）。不训练、不编码。

用法（zeroshot-gpu 环境）：python tools/prepare_separate_fit_20261103.py --dataset bridge
输出：deployment/separate_fit_v1/data/<dataset>/{inputs.npz, plan.npz, normalizer.json, inputs_receipt.json}
      reports/separate_fit_preparation_20261103/<dataset>/receipt.json
已存在就拒绝覆盖。

取样规则（seed 42，看结果前写定）：
- 分片随机排序，每个分片最多取 20 条有指令的示教，凑够约 19000 个样本帧为止（多个分片，保证场景多样）。
- 示教级别随机划分：先划留出约 3000 帧，其余做训练（最多 16000 帧，超出的示教整条丢掉）。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'deployment/separate_fit_v1'
sys.path.insert(0, str(BUNDLE))
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
SEED = 42
PER_SHARD = 20
TRAIN_FRAMES = 16000
HELDOUT_FRAMES = 3000
UPDATES = 8192
BATCH = 16


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True); args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import tensorflow as tf
    from transformers import CLIPTokenizer
    from safetensors import safe_open
    import separate_fit_data as sd
    tf.config.set_visible_devices([], 'GPU')
    name = args.dataset; spec = sd.DATASETS[name]
    data = BUNDLE / 'data' / name; report = ROOT / 'reports/separate_fit_preparation_20261103' / name
    if data.exists() or report.exists():
        raise FileExistsError(f'{name}: already prepared; do not overwrite')
    started = time.monotonic(); rng = np.random.default_rng(SEED)

    files = sd.shard_files(name); order = rng.permutation(len(files))
    episodes, skipped, frames = [], 0, 0
    for f in order:
        taken = 0
        for i, raw in enumerate(tf.data.TFRecordDataset(files[f])):
            ep = sd.parse_episode(name, raw.numpy())
            if not ep['text'] or len(ep['pos']) < 2:
                skipped += 1
                continue
            ep.update(shard=Path(files[f]).name, record=i)
            ep['keep'] = sd.sample_indices(len(ep['pos']), spec['hz'])
            episodes.append(ep); frames += len(ep['keep']); taken += 1
            if taken >= PER_SHARD:
                break
        print(f'{name}: shards read {len(set(e["shard"] for e in episodes))}, episodes {len(episodes)}, frames {frames}', flush=True)
        if frames >= TRAIN_FRAMES + HELDOUT_FRAMES:
            break

    # 示教级别划分
    perm = rng.permutation(len(episodes)); role = np.full(len(episodes), -1); held = train = 0
    for e in perm:
        n = len(episodes[e]['keep'])
        if held < HELDOUT_FRAMES:
            role[e] = 1; held += n
        elif train + n <= TRAIN_FRAMES or train == 0:
            role[e] = 0; train += n
    texts = sorted({episodes[e]['text'] for e in range(len(episodes)) if role[e] >= 0}); text_id = {t: i for i, t in enumerate(texts)}

    parts, bindings = [], []
    for e, ep in enumerate(episodes):
        if role[e] < 0:
            continue
        grip = sd.close_positive(name, ep['grip_raw'])
        targets, held_mask = sd.future_targets(ep['pos'], grip, spec['hz'])
        k = ep['keep']
        parts.append({'images': np.stack([sd.decode_image(ep['images'][j]) for j in k]),
                      'raw_targets': targets[k], 'held': held_mask[k], 'split': np.full(len(k), role[e], np.uint8),
                      'episode_id': np.full(len(k), e, np.int32), 'obs_index': k.astype(np.int16),
                      'text_index': np.full(len(k), text_id[ep['text']], np.int32)})
        bindings.append({'episode_id': e, 'shard': ep['shard'], 'record': ep['record'], 'role': ['train', 'heldout'][role[e]],
                         'text': ep['text'], 'steps': len(ep['pos']), 'samples': len(k),
                         'position_sha256': hashlib.sha256(ep['pos'].tobytes()).hexdigest()})
    a = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    normalizer = sd.fit_normalizer(a['raw_targets'][a['split'] == 0])
    a['targets'] = sd.normalize_targets(a['raw_targets'], normalizer)
    a['mask'] = np.ones((len(a['targets']), sd.HORIZON, 1), np.float32)
    tokens = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)(texts, padding=True, truncation=True,
                                                                         max_length=77, return_tensors='np')
    a['input_ids'] = tokens['input_ids']; a['attention_mask'] = tokens['attention_mask']
    train_ids = np.flatnonzero(a['split'] == 0)
    plan = rng.choice(train_ids, size=(UPDATES, BATCH), replace=True)

    data.mkdir(parents=True); report.mkdir(parents=True)
    np.savez_compressed(data / 'inputs.npz', **a); np.savez_compressed(data / 'plan.npz', batches=plan)
    (data / 'normalizer.json').write_text(json.dumps(normalizer, indent=2) + '\n', encoding='utf-8', newline='\n')
    text_hash = hashlib.sha256(); keys = []
    with safe_open(CLIP / 'model.safetensors', framework='pt', device='cpu') as weights:
        for key in sorted(k for k in weights.keys() if k.startswith('text_model.')):
            if key.endswith('position_ids'):
                continue
            text_hash.update(key.encode()); text_hash.update(weights.get_tensor(key).contiguous().numpy().tobytes()); keys.append(key)
    tr, ho = a['split'] == 0, a['split'] == 1
    end = np.linalg.norm(a['raw_targets'][:, -1, :3], axis=1)
    receipt = {'format': 'separate-fit-inputs-v1', 'dataset': name, 'spec': {k: v for k, v in spec.items()},
               'label': 'future EEF displacement at 0.2..3.2 s (nominal clock, linear interpolation, held after end) + close-positive gripper',
               'seed': SEED, 'per_shard_cap': PER_SHARD, 'shards_read': sorted({b['shard'] for b in bindings}),
               'episodes': {'train': int(sum(b['role'] == 'train' for b in bindings)), 'heldout': int(sum(b['role'] == 'heldout' for b in bindings)),
                            'read_but_unused': int((role < 0).sum()), 'skipped_no_text': skipped},
               'train_frames': int(tr.sum()), 'heldout_frames': int(ho.sum()), 'unique_texts': len(texts),
               'heldout_texts_seen_in_train': float(np.isin(np.unique(a['text_index'][ho]), np.unique(a['text_index'][tr])).mean()),
               'end_displacement_m_median': {'train': float(np.median(end[tr])), 'heldout': float(np.median(end[ho]))},
               'held_fraction': float(a['held'].mean()),
               'training_updates': UPDATES, 'batch_size': BATCH,
               'inputs_sha256': sha(data / 'inputs.npz'), 'inputs_bytes': (data / 'inputs.npz').stat().st_size,
               'plan_sha256': sha(data / 'plan.npz'), 'normalizer_sha256': sha(data / 'normalizer.json'),
               'text_parameter_names': keys, 'text_parameters_sha256': text_hash.hexdigest(),
               'libero_data_used': False, 'model_loaded': False, 'elapsed_seconds': time.monotonic() - started,
               'row_bindings': bindings}
    for path in (data / 'inputs_receipt.json', report / 'receipt.json'):
        path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in receipt.items() if k not in ('row_bindings', 'text_parameter_names', 'shards_read')},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
