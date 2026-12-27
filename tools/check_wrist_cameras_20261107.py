"""查本机哪些数据集有腕部相机：Bridge v2 有 image_3 的比例（等间隔 10 个分片）、各数据集腕部画面示例图。
只读数据，输出 reports/wrist_camera_check_20261107/{summary.json, examples.png}。zeroshot-gpu 环境。
"""
import glob
import json
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/wrist_camera_check_20261107'
BRIDGE = 'E:/dataset/bridge_v2_0.0.1/0.0.1/bridge_data_v2-train.tfrecord-*'
FANUC = 'E:/dataset/fanuc_manipulation/1.0.0/fanuc_manipulation-*.tfrecord-*'


def tf_episodes(pattern, shards):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    files = sorted(glob.glob(pattern))
    for f in [files[i] for i in np.linspace(0, len(files) - 1, shards).round().astype(int)]:
        for raw in tf.data.TFRecordDataset(f):
            yield f, tf.train.Example.FromString(raw.numpy()).features.feature


def jpeg(feature, key, i):
    return np.asarray(Image.open(BytesIO(feature[key].bytes_list.value[i])).convert('RGB').resize((160, 160)))


def main():
    OUT.mkdir(parents=True, exist_ok=True); tiles, summary = [], {}
    # Bridge：episode_metadata/has_image_k 实测全是 0（连 image_0 也是），不可信；没有的视角是约 1.6 KB 的空白占位图，按字节数判断
    counts, n, shown = {k: 0 for k in range(4)}, 0, set()
    for _, ft in tf_episodes(BRIDGE, 10):
        n += 1
        for k in range(4):
            real = max(len(b) for b in ft[f'steps/observation/image_{k}'].bytes_list.value) > 4000
            counts[k] += int(real)
            if real and k not in shown and (k == 0 or 0 in shown):
                tiles.append((f'Bridge image_{k}', jpeg(ft, f'steps/observation/image_{k}', 0))); shown.add(k)
    summary['bridge_v2'] = {'episodes_checked': n, 'fraction_with_image_k': {k: counts[k] / n for k in counts}}
    for _, ft in tf_episodes(FANUC, 1):
        tiles += [('Fanuc image', jpeg(ft, 'steps/observation/image', 0)), ('Fanuc wrist_image', jpeg(ft, 'steps/observation/wrist_image', 0))]
        summary['fanuc'] = {'wrist_key': 'steps/observation/wrist_image'}
        break
    for name, path, flip in (('VIOLA', sorted(glob.glob('E:/dataset/VIOLA-dataset/*/augmented_demo.hdf5'))[0], False),
                             ('LIBERO', sorted(glob.glob('D:/ntu_related/dissertation/dataset/LIBERO/libero_goal/*.hdf5'))[0], True)):
        with h5py.File(path, 'r') as h:
            d = sorted(h['data'].keys())[0]
            for key in ('agentview_rgb', 'eye_in_hand_rgb'):
                im = h[f'data/{d}/obs/{key}'][0]
                tiles.append((f'{name} {key}', np.asarray(Image.fromarray(im[::-1] if flip else im).resize((160, 160)))))
    sheet = np.concatenate([t for _, t in tiles], 1); Image.fromarray(sheet).save(OUT / 'examples.png')
    summary['examples_order'] = [n for n, _ in tiles]
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8'); print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
