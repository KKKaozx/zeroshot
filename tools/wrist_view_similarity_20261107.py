"""检查：跨数据集时腕部画面是否比外部画面更像。规则见 docs/WRIST_VIEW_SIMILARITY_CHECK_20261107.md。
相似度算法、抽样规则与 q6_dataset_similarity.py 相同；外部和腕部用同样的示教、同样的帧。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/wrist_view_similarity_20261107.py
"""
import glob
import json
import sys
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment/open_questions_20261102')]
from q6_dataset_similarity import BANK, BANK_EPISODES, QUERY_EPISODES, SUITES, LIBERO, VIOLA, CLIP, DINO, MAPPING, MODELS  # noqa: E402

OUT = ROOT / 'reports/wrist_camera_check_20261107/wrist_similarity.json'
FANUC = 'E:/dataset/fanuc_manipulation/1.0.0/fanuc_manipulation-*.tfrecord-*'


def split(episodes):
    """episodes: 每条是 [(外部帧, 腕部帧), ...]。返回 {view: (查询, 画面库)}，两个视角取同样的帧。"""
    query, bank, per = [], [], BANK // BANK_EPISODES
    for pairs in episodes:
        if len(pairs) < 4:
            continue
        if len(query) < 2 * QUERY_EPISODES:
            query += [pairs[0], pairs[len(pairs) // 2]]
        else:
            bank += [pairs[i] for i in np.linspace(0, len(pairs) - 1, per).round().astype(int)]
            if len(bank) >= BANK:
                bank = bank[:BANK]
                return {v: ([p[v] for p in query], [p[v] for p in bank]) for v in (0, 1)}
    raise ValueError(f'Not enough episodes: query {len(query)}, bank {len(bank)}')


def fanuc_episodes():
    import tensorflow as tf
    from PIL import Image
    tf.config.set_visible_devices([], 'GPU')
    readers = [iter(tf.data.TFRecordDataset(f)) for f in sorted(glob.glob(FANUC))]
    while readers:      # 和 q6 一样，各分片轮流取一条
        for r in list(readers):
            try:
                raw = next(r)
            except StopIteration:
                readers.remove(r); continue
            ft = tf.train.Example.FromString(raw.numpy()).features.feature
            ext, wrist = (ft[f'steps/observation/{k}'].bytes_list.value for k in ('image', 'wrist_image'))
            yield [(np.asarray(Image.open(BytesIO(a)).convert('RGB')), np.asarray(Image.open(BytesIO(b)).convert('RGB')))
                   for a, b in zip(ext, wrist)]


def hdf5_episodes(files, flip):
    handles = [h5py.File(f, 'r') for f in files]
    demos = [sorted(h['data'].keys(), key=lambda k: int(k.split('_')[1])) for h in handles]
    for i in range(max(map(len, demos))):
        for h, d in zip(handles, demos):
            if i < len(d):
                a, b = h[f'data/{d[i]}/obs/agentview_rgb'][()], h[f'data/{d[i]}/obs/eye_in_hand_rgb'][()]
                yield list(zip(a[:, ::-1], b[:, ::-1])) if flip else list(zip(a, b))


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    import online_policy as op
    policy = op.load_policy(MODELS['B3_vision_delta_aug'], clip_dir=CLIP, dino_dir=DINO,
                            mapping=json.loads(MAPPING.read_text(encoding='utf-8')), device='cuda', sampling_seed=1101)

    def embed(frames):
        f = np.array([policy._visual(np.ascontiguousarray(x))[0, 0].cpu().numpy() for x in frames], np.float32)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    libero_files = sorted(LIBERO / s / p.name for s in SUITES for p in sorted((LIBERO / s).glob('*_demo.hdf5')))
    sources = {'fanuc': fanuc_episodes(), 'libero': hdf5_episodes(libero_files, flip=True),
               'viola_sim': hdf5_episodes(sorted(VIOLA.glob('*/augmented_demo.hdf5')), flip=False)}
    sets = {}
    for name, episodes in sources.items():
        for view, (q, b) in split(episodes).items():
            sets[(name, ('external', 'wrist')[view])] = (embed(q), embed(b))
        print('EMBEDDED', name, flush=True)
    sim = lambda qn, bn, v: float((sets[(qn, v)][0] @ sets[(bn, v)][1].T).max(1).mean())
    out = {'rule': 'docs/WRIST_VIEW_SIMILARITY_CHECK_20261107.md', 'bank_size': BANK,
           'method': 'mean over query frames of nearest-neighbour DINO CLS cosine (same as q6)', 'cross': {}, 'self': {}}
    for v in ('external', 'wrist'):
        out['cross'][v] = {'libero_to_fanuc': sim('libero', 'fanuc', v), 'fanuc_to_libero': sim('fanuc', 'libero', v),
                           'libero_to_viola_sim': sim('libero', 'viola_sim', v)}
        out['self'][v] = {n: sim(n, n, v) for n in sources}
    out['wrist_minus_external_libero_to_fanuc'] = out['cross']['wrist']['libero_to_fanuc'] - out['cross']['external']['libero_to_fanuc']
    out['wrist_clearly_closer'] = bool(out['wrist_minus_external_libero_to_fanuc'] >= 0.10)
    OUT.write_text(json.dumps(out, indent=2), encoding='utf-8'); print(json.dumps(out, indent=1)); print('WRITTEN', OUT)


if __name__ == '__main__':
    main()
