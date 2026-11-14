"""待排除清单第6项：各本地数据集的画面，与 Bridge、与 LIBERO 分别有多像？（本机，不训练、不读动作）

目的：为"画面相似度 vs 泛化"实验挑数据集。如果各数据集的相似度拉不开档，后面的训练实验就没有意义。

方法与 q2/q3 相同：B3 策略的冻结 DINO 前处理（letterbox 224，fp16 往返），取 CLS，算余弦。
最近邻余弦会随画面库变大而变高，所以所有画面库固定为同样大小 BANK 张，查询画面也固定数量。
抽样规则在看任何图像之前写定：
  - TFRecord 数据集：等间隔取分片，按分片顺序读 episode；前 QUERY_EPISODES 条作查询（第一帧+中间帧），
    之后的 BANK_EPISODES 条作画面库（每条等间隔取 BANK/BANK_EPISODES 帧）；少于 4 帧的 episode 跳过。
  - VIOLA / LIBERO（hdf5）：同样规则，按任务轮流取 demo；LIBERO 用四个正式套件 40 个任务。
  - Bridge：查询 = 缓存开发窗口 64 个；画面库 = 缓存训练窗口中固定种子随机 BANK 个（只用原图视角）。
"""
import json
import sys
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / 'deployment/patch_readout_v2'
sys.path[:0] = [str(V2), str(ROOT / 'code'), str(ROOT / 'diagnostics')]
from offline_gate2 import CLIP, DINO, MAPPING, MODELS  # noqa: E402
from offline_direction_check import LIBERO  # noqa: E402

CACHE = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
OUT = ROOT / 'reports/open_questions_20261102/q6_dataset_similarity.json'
SHEET = ROOT / 'reports/open_questions_20261102/q6_dataset_examples.png'
QUERY_EPISODES, BANK_EPISODES, BANK, SHARDS, SEED = 40, 50, 2000, 10, 20261103
SUITES = ('libero_goal', 'libero_object', 'libero_spatial', 'libero_10')
TFRECORD = {
    'fractal': ('E:/dataset/fractal20220817_0.1.0/0.1.0', 'fractal20220817_data-train.tfrecord-*', 'steps/observation/image'),
    'language_table': ('E:/dataset/language_table_0.1.0/0.1.0', 'language_table-train.tfrecord-*', 'steps/observation/rgb'),
    'bc_z': ('D:/ntu_related/dissertation/dataset/OpenX/bc_z_1.0.0/1.0.0', 'bc_z-train.tfrecord-*', 'steps/observation/image'),
    'fanuc': ('E:/dataset/fanuc_manipulation/1.0.0', 'fanuc_manipulation-*.tfrecord-*', 'steps/observation/image'),
}
VIOLA = Path('E:/dataset/VIOLA-dataset')


def split(episodes):
    """episodes: 可迭代的帧列表（upright uint8 RGB）。返回 (查询帧, 画面库帧, 第一个查询 episode 的首帧)。"""
    query, bank, example = [], [], None
    per = BANK // BANK_EPISODES
    for frames in episodes:
        if len(frames) < 4:
            continue
        if len(query) < 2 * QUERY_EPISODES:
            query += [frames[0], frames[len(frames) // 2]]
            example = frames[0] if example is None else example
        else:
            bank += [frames[i] for i in np.linspace(0, len(frames) - 1, per).round().astype(int)]
            if len(bank) >= BANK:
                return query, bank[:BANK], example
    raise ValueError(f'Not enough episodes: query {len(query)}, bank {len(bank)}')


def tfrecord_episodes(root, pattern, key):
    import tensorflow as tf
    from PIL import Image
    tf.config.set_visible_devices([], 'GPU')   # TF 只读文件，显存留给 DINO
    files = sorted(Path(root).glob(pattern))
    # 大数据集等间隔取 SHARDS 个分片；Fanuc 这类分片很小（约 100 个）的就全部轮流读
    picks = files if len(files) < 200 else [files[i] for i in np.linspace(0, len(files) - 1, SHARDS).round().astype(int)]
    readers = [iter(tf.data.TFRecordDataset(str(f))) for f in picks]
    while readers:      # 各分片轮流取一条，避免查询全部来自同一分片
        for r in list(readers):
            try:
                raw = next(r)
            except StopIteration:
                readers.remove(r)
                continue
            ex = tf.train.Example.FromString(raw.numpy())
            yield [np.asarray(Image.open(BytesIO(b)).convert('RGB')) for b in ex.features.feature[key].bytes_list.value]


def hdf5_episodes(files, flip):
    handles = [h5py.File(f, 'r') for f in files]
    demos = [sorted(h['data'].keys(), key=lambda k: int(k.split('_')[1])) for h in handles]
    for i in range(max(map(len, demos))):
        for h, d in zip(handles, demos):
            if i < len(d):
                rgb = h[f'data/{d[i]}/obs/agentview_rgb'][()]
                # LIBERO 存的是 OpenGL 倒置图像；本地 VIOLA 副本已经是正向（看示例图确认：不翻时机械臂在远端）
                yield list(rgb[:, ::-1] if flip else rgb)


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    import online_policy as op
    from PIL import Image
    policy = op.load_policy(MODELS['B3_vision_delta_aug'], clip_dir=CLIP, dino_dir=DINO,
                            mapping=json.loads(MAPPING.read_text(encoding='utf-8')), device='cuda', sampling_seed=1101)

    def embed(frames):
        f = np.array([policy._visual(np.ascontiguousarray(x))[0, 0].cpu().numpy() for x in frames], np.float32)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    sets, examples = {}, {}
    vis = np.load(CACHE / 'visual_views.npy', mmap_mode='r')
    with np.load(CACHE / 'numeric.npz') as z:
        role = z['role']
    rng = np.random.default_rng(SEED)
    train_rows = np.sort(rng.choice(np.flatnonzero(role == 0), BANK, replace=False))
    cls = lambda rows: (lambda a: a / np.linalg.norm(a, axis=1, keepdims=True))(np.asarray(vis[rows, 0, 0], np.float32))
    sets['bridge'] = (cls(np.flatnonzero(role == 1)), cls(train_rows))

    sources = {'libero': hdf5_episodes(sorted(LIBERO / s / f for s in SUITES for f in
                                               sorted(p.name for p in (LIBERO / s).glob('*_demo.hdf5'))), flip=True),
               'viola_sim': hdf5_episodes(sorted(VIOLA.glob('*/augmented_demo.hdf5')), flip=False)}
    sources.update({k: tfrecord_episodes(*v) for k, v in TFRECORD.items()})
    for name, episodes in sources.items():
        q, b, ex = split(episodes)
        sets[name] = (embed(q), embed(b))
        examples[name] = ex
        print('EMBEDDED', name, len(q), len(b), flush=True)

    names = list(sets)
    matrix = {qn: {bn: float((sets[qn][0] @ sets[bn][1].T).max(1).mean()) for bn in names} for qn in names}
    out = {'method': 'mean over query frames of nearest-neighbour DINO CLS cosine; every bank has the same size',
           'bank_size': BANK, 'query_frames': {n: len(sets[n][0]) for n in names},
           'bridge_dev_to_full_train_reference': 0.845, 'matrix_query_to_bank': matrix,
           'notes': {'viola_sim': 'VIOLA local copy is robosuite simulation with a Panda arm (env_args), not real robot',
                     'bridge': 'query = 64 cached dev windows; bank = random cached train windows, original view only'}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding='utf-8')
    tiles = [Image.fromarray(np.asarray(examples[n])).convert('RGB').resize((192, 192)) for n in examples]
    sheet = Image.new('RGB', (192 * len(tiles), 192))
    for i, t in enumerate(tiles):
        sheet.paste(t, (192 * i, 0))
    sheet.save(SHEET)
    print('ORDER', list(examples))
    for qn in names:
        print('ROW', qn, ' '.join(f'{bn}={matrix[qn][bn]:.3f}' for bn in names))
    print('Q6_WRITTEN', OUT)


if __name__ == '__main__':
    main()
