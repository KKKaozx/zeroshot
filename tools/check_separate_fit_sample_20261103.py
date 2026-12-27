"""第 1 步小样本检查：每个数据集取约 200 个样本帧，画图核对图像方向、标签曲线、夹爪极性。

只读 E 盘/D 盘数据，输出写到 reports/separate_fit_preparation_20261103/sample/。不训练、不加载模型。
分两步跑（项目环境没有 matplotlib）：
  zeroshot-gpu 环境：python tools/check_separate_fit_sample_20261103.py          # 读数据，存 *_trace.npz + summary.json
  ee6483 环境：      python tools/check_separate_fit_sample_20261103.py --plot   # 只读 npz 画图
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment/separate_fit_v1'))
OUT = ROOT / 'reports/separate_fit_preparation_20261103/sample'
FRAMES = 200
MAX_EPISODES = 60


def collect():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import tensorflow as tf
    import separate_fit_data as sd
    tf.config.set_visible_devices([], 'GPU')
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    OUT.mkdir(parents=True)
    mean = np.array([.48145466, .4578275, .40821073]); std = np.array([.26862954, .26130258, .27577711])

    def as_model_sees(raw):
        x = sd.prepare_pixels(raw)[0].permute(1, 2, 0).numpy()
        return (np.clip(x * std + mean, 0, 1) * 255).astype(np.uint8)

    summary = {}
    for name, spec in sd.DATASETS.items():
        files = sd.shard_files(name)
        episodes, skipped, frames = [], 0, 0
        for raw in tf.data.TFRecordDataset(files[0]):
            ep = sd.parse_episode(name, raw.numpy())
            if not ep['text']:
                skipped += 1
                continue
            episodes.append(ep); frames += len(sd.sample_indices(len(ep['pos']), spec['hz']))
            changes = [e for e in episodes if e['grip_raw'] is not None and np.ptp(e['grip_raw']) > 0.5]
            if (frames >= FRAMES and (spec['gripper'] is None or changes)) or len(episodes) >= MAX_EPISODES:
                break
        polarity = spec['gripper'][3] if spec['gripper'] else None
        disp_end, held_frac, step = [], [], []
        for ep in episodes:
            grip = sd.close_positive(name, ep['grip_raw']) if polarity not in (None, 'unknown') else None
            targets, held = sd.future_targets(ep['pos'], grip, spec['hz'])
            keep = sd.sample_indices(len(ep['pos']), spec['hz'])
            ep['targets'], ep['grip'] = targets, grip
            disp_end.append(np.linalg.norm(targets[keep, -1, :3], axis=1)); held_frac.append(held[keep].mean(1))
            step.append(np.linalg.norm(np.diff(ep['pos'], axis=0), axis=1))
        disp_end, held_frac, step = map(np.concatenate, (disp_end, held_frac, step))
        summary[name] = {'shard': Path(files[0]).name, 'episodes': len(episodes), 'empty_text_skipped': skipped,
                         'sample_frames': int(frames), 'hz_nominal': spec['hz'], 'gripper_polarity': polarity,
                         'median_step_m': float(np.median(step)),
                         'end_displacement_3p2s_m': {'median': float(np.median(disp_end)), 'p90': float(np.percentile(disp_end, 90))},
                         'held_fraction_mean': float(held_frac.mean()),
                         'texts': sorted({e['text'] for e in episodes})[:6]}

        picks = np.linspace(0, len(episodes) - 1, 4).round().astype(int)
        changes = [e for e in episodes if e['grip_raw'] is not None and np.ptp(e['grip_raw']) > 0.5]
        ep = changes[0] if changes else max(episodes, key=lambda e: len(e['pos']))
        keep = sd.sample_indices(len(ep['pos']), spec['hz'])
        trace = {'firsts': np.stack([as_model_sees(sd.decode_image(episodes[e]['images'][0])) for e in picks]),
                 'first_texts': np.array([episodes[e]['text'] for e in picks]), 'text': np.array(ep['text']),
                 'hz': spec['hz'], 'offsets': sd.OFFSETS, 'pos': ep['pos'], 'keep': keep, 'targets': ep['targets'][keep]}
        if ep['grip_raw'] is not None:
            hi, lo = int(np.argmax(ep['grip_raw'])), int(np.argmin(ep['grip_raw']))
            trace.update(grip_raw=ep['grip_raw'], thumb_index=np.array([hi, lo]),
                         thumbs=np.stack([as_model_sees(sd.decode_image(ep['images'][k])) for k in (hi, lo)]))
            if ep['grip'] is not None:
                trace['grip'] = ep['grip']
        np.savez_compressed(OUT / f'{name}_trace.npz', **trace)
        print(name, json.dumps(summary[name], ensure_ascii=False), flush=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def plot():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for path in sorted(OUT.glob('*_trace.npz')):
        name = path.name[:-len('_trace.npz')]
        z = np.load(path); hz = float(z['hz']); t = np.arange(len(z['pos'])) / hz; keep = z['keep']
        # 第1行 4 条示教首帧（模型看到的样子）；第2行轨迹+标签；第3行夹爪原始值与最大/最小两张图
        fig = plt.figure(figsize=(16, 11)); fig.suptitle(f'{name}  ({hz:g} Hz nominal)')
        for i, (img, text) in enumerate(zip(z['firsts'], z['first_texts'])):
            ax = fig.add_subplot(3, 4, i + 1); ax.imshow(img); ax.set_title(str(text)[:45], fontsize=8); ax.axis('off')
        ax = fig.add_subplot(3, 1, 2)
        for d, c in zip(range(3), 'rgb'):
            ax.plot(t, z['pos'][:, d], c, label='xyz'[d] + ' (recorded)')
            ax.plot(t[keep] + z['offsets'][-1], z['pos'][keep, d] + z['targets'][:, -1, d], c + 'o', ms=3, alpha=.6)
            ax.plot(t[keep] + z['offsets'][0], z['pos'][keep, d] + z['targets'][:, 0, d], c + 'x', ms=3, alpha=.6)
        ax.set_xlabel('seconds'); ax.set_ylabel('m'); ax.legend(fontsize=8)
        ax.set_title(f'"{z["text"]}": lines = recorded EEF; x = label at +0.2 s, o = label at +3.2 s '
                     '(must sit on the lines; flat after the end = held)', fontsize=9)
        if 'grip_raw' in z:
            ax = fig.add_subplot(3, 4, 9); ax.plot(t, z['grip_raw'], 'k', label='raw')
            if 'grip' in z:
                ax.plot(t, z['grip'], 'm--', label='closed=1')
            ax.set_title('gripper signal', fontsize=9); ax.legend(fontsize=7)
            for j, (img, k, label) in enumerate(zip(z['thumbs'], z['thumb_index'], ('max raw', 'min raw'))):
                ax = fig.add_subplot(3, 4, 10 + j); ax.imshow(img); ax.axis('off')
                ax.set_title(f'{label}={z["grip_raw"][k]:.2f} at {t[k]:.1f}s', fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f'{name}.png', dpi=80); plt.close(fig)
        print('wrote', OUT / f'{name}.png')


if __name__ == '__main__':
    plot() if '--plot' in sys.argv else collect()
