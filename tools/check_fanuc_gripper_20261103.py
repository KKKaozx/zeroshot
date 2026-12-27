"""Fanuc 夹爪极性检查：从 pick_and_place 分片读一条有夹爪变化的示教，存 state[6] 曲线和最大/最小两帧。

输出 reports/separate_fit_preparation_20261103/sample/fanuc_gripper.png（只读数据，不覆盖已有文件）。
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment/separate_fit_v1'))
OUT = ROOT / 'reports/separate_fit_preparation_20261103/sample/fanuc_gripper.png'


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import tensorflow as tf
    from PIL import Image, ImageDraw
    import separate_fit_data as sd
    tf.config.set_visible_devices([], 'GPU')
    if OUT.exists():
        raise FileExistsError(OUT)
    files = [f for f in sd.shard_files('fanuc') if 'pick_and_place' in f]
    for raw in tf.data.TFRecordDataset(files[0]):
        ep = sd.parse_episode('fanuc', raw.numpy())
        if np.ptp(ep['grip_raw']) > 0.5:
            break
    g = ep['grip_raw']; t = np.arange(len(g)) / 10
    change = np.flatnonzero(np.diff(g) != 0)
    print('text:', ep['text'], '| steps', len(g), '| values', np.unique(g).tolist(), '| changes at s', (t[change + 1]).round(1).tolist())
    print('z at changes (m):', ep['pos'][change + 1, 2].round(3).tolist())
    # 每次变化前 1 秒和后 1 秒各一帧，原图（正向）拼成一排，标注 state[6]
    frames = []
    for k in change[:2]:
        for j in (max(0, k - 10), min(len(g) - 1, k + 11)):
            img = Image.open(__import__('io').BytesIO(ep['images'][j])).convert('RGB').resize((256, 256))
            ImageDraw.Draw(img).text((6, 6), f't={t[j]:.1f}s state6={g[j]:.0f}', fill=(255, 0, 0))
            frames.append(img)
    canvas = Image.new('RGB', (256 * len(frames), 256))
    for i, f in enumerate(frames):
        canvas.paste(f, (256 * i, 0))
    canvas.save(OUT); print('wrote', OUT)


if __name__ == '__main__':
    main()
