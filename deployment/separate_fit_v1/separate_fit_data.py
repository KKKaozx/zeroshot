"""五个真实数据集分别训练的数据合同（计划 docs/SEPARATE_FIT_CROSS_PLAN_20261103.md）。

各数据集原始动作格式不同，不用；统一用"末端位置将来会到哪里"做标签：
当前帧之后 0.2、0.4……3.2 秒的末端位置减当前位置（按名义频率线性插值），夹爪统一成闭合=1。
示教结束后按"停在最后位置"处理（held），掩码仍为 1；报告里统计 held 比例。
"""
from io import BytesIO
from pathlib import Path

import numpy as np

HORIZON = 16
OFFSETS = 0.2 * np.arange(1, HORIZON + 1)     # 秒
SAMPLE_HZ = 5                                  # 观测样本大约按 5Hz 取（目标仍用完整轨迹插值）
IMAGE = 128

# position: (字段, 每步维数, 取前几维)；gripper: (字段, 每步维数, 第几维, 极性)
# 极性 open_positive 表示数值大=张开，需要反过来；close_positive 表示数值大=闭合
DATASETS = {
    'bridge': dict(root='E:/dataset/bridge_v2_0.0.1/0.0.1', pattern='bridge_data_v2-train.tfrecord-*',
                   image='steps/observation/image_0', text='steps/language_instruction', hz=5,
                   position=('steps/observation/state', 7, 3), gripper=('steps/observation/state', 7, 6, 'open_positive')),
    'fractal': dict(root='E:/dataset/fractal20220817_0.1.0/0.1.0', pattern='fractal20220817_data-train.tfrecord-*',
                    image='steps/observation/image', text='steps/observation/natural_language_instruction', hz=3,
                    position=('steps/observation/base_pose_tool_reached', 7, 3),
                    gripper=('steps/observation/gripper_closed', 1, 0, 'close_positive')),
    'bc_z': dict(root='D:/ntu_related/dissertation/dataset/OpenX/bc_z_1.0.0/1.0.0', pattern='bc_z-train.tfrecord-*',
                 image='steps/observation/image', text='steps/observation/natural_language_instruction', hz=10,
                 position=('steps/observation/present/xyz', 3, 3),
                 gripper=('steps/observation/present/sensed_close', 1, 0, 'close_positive')),
    'language_table': dict(root='E:/dataset/language_table_0.1.0/0.1.0', pattern='language_table-train.tfrecord-*',
                           image='steps/observation/rgb', text='steps/observation/instruction', hz=5,
                           position=('steps/observation/effector_translation', 2, 2), gripper=None),
    'fanuc': dict(root='E:/dataset/fanuc_manipulation/1.0.0', pattern='fanuc_manipulation-*.tfrecord-*',
                  image='steps/observation/image', text='steps/language_instruction', hz=10,
                  position=('steps/observation/end_effector_state', 7, 3),
                  # 2026-11-03 看 pick_and_place 示教：贴近桌面时 0->1 抓起，到杯口 1->0 放下，所以 1=闭合
                  gripper=('steps/observation/state', 13, 6, 'close_positive')),
}


def shard_files(name):
    spec = DATASETS[name]
    return sorted(str(p) for p in Path(spec['root']).glob(spec['pattern']))


def instruction(name, feature):
    spec = DATASETS[name]
    if name == 'language_table':      # 以 Unicode 码点存成 int，每步 512 个，0 为填充
        codes = feature[spec['text']].int64_list.value[:512]
        return bytes(int(c) for c in codes if c).decode('utf-8').strip()
    values = feature[spec['text']].bytes_list.value
    return values[0].decode('utf-8').strip() if len(values) else ''


def parse_episode(name, raw):
    """TFRecord 一条示教 -> dict(text, pos[T,3], grip_raw[T] 或 None, jpeg 列表)。不解码图像。"""
    import tensorflow as tf
    spec = DATASETS[name]
    feature = tf.train.Example.FromString(raw).features.feature
    key, dim, keep = spec['position']
    pos = np.asarray(feature[key].float_list.value, np.float64).reshape(-1, dim)[:, :keep]
    if keep == 2:
        pos = np.concatenate([pos, np.zeros((len(pos), 1))], axis=1)     # Language Table 没有 z
    grip = None
    if spec['gripper']:
        gkey, gdim, gcol, _ = spec['gripper']
        grip = np.asarray(feature[gkey].float_list.value, np.float64).reshape(-1, gdim)[:, gcol]
    images = list(feature[spec['image']].bytes_list.value)
    if len(images) != len(pos) or (grip is not None and len(grip) != len(pos)):
        raise ValueError(f'{name}: step count differs between image/position/gripper')
    return {'text': instruction(name, feature), 'pos': pos, 'grip_raw': grip, 'images': images}


def close_positive(name, grip_raw):
    """原始夹爪信号 -> 闭合=1 / 张开=0。Language Table 没有夹爪，全为 0。"""
    spec = DATASETS[name]
    if grip_raw is None:
        return None
    polarity = spec['gripper'][3]
    if polarity == 'unknown':
        raise ValueError(f'{name}: gripper polarity not checked yet')
    closed = grip_raw > 0.5
    return (~closed if polarity == 'open_positive' else closed).astype(np.float32)


def future_targets(pos, grip, hz):
    """pos[T,3]、grip[T]（闭合=1，可为 None）-> targets[T,16,7]=[dx,dy,dz,0,0,0,夹爪]，held[T,16]。"""
    pos = np.asarray(pos, np.float64)
    t = np.arange(len(pos)) / hz
    query = t[:, None] + OFFSETS[None, :]
    held = query > t[-1] + 1e-9
    clipped = np.minimum(query, t[-1])
    future = np.stack([np.interp(clipped, t, pos[:, d]) for d in range(3)], axis=-1)
    targets = np.zeros((len(pos), HORIZON, 7), np.float32)
    targets[..., :3] = future - pos[:, None, :]
    if grip is not None:
        index = np.searchsorted(t, clipped, side='right') - 1        # 该时刻之前最近的一步
        targets[..., 6] = np.asarray(grip)[index]
    return targets, held


def sample_indices(length, hz):
    return np.arange(0, length, max(1, int(round(hz / SAMPLE_HZ))))


def decode_image(jpeg):
    """正向图像 -> 128x128，再翻成 OpenGL 方向（训练代码 prepare_pixels 会翻回正向，与 VIOLA/LIBERO 一致）。"""
    from PIL import Image
    image = Image.open(BytesIO(jpeg)).convert('RGB').resize((IMAGE, IMAGE), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(image, np.uint8)[::-1])


def fit_normalizer(train_targets):
    """只用训练帧：每维 min/max -> [-1,1]（16 个时间点合在一起拟合）；恒定维（转动、LT 的 z/夹爪）scale=0，解码为常数。"""
    t = np.asarray(train_targets, np.float64).reshape(-1, 7)
    low, high = t.min(0), t.max(0); scale = (high - low) / 2
    scale = np.where(scale <= 1e-6, 0., scale)
    return {'center': ((high + low) / 2).tolist(), 'scale': scale.tolist(),
            'train_target_mean': np.asarray(train_targets, np.float64).mean(0).tolist(),     # [16,7] 训练均值基线
            'scope': 'Fit on this dataset train split only'}


def normalize_targets(targets, normalizer):
    scale = np.asarray(normalizer['scale']); denom = np.where(scale > 0, scale, 1.)
    return ((np.asarray(targets) - normalizer['center']) / denom * (scale > 0)).astype(np.float32)


def decode_targets(values, normalizer):
    values = np.asarray(values, np.float32)
    if values.shape[-1:] != (7,) or not np.isfinite(values).all():
        raise ValueError('Finite [...,7] predictions required')
    return (np.asarray(normalizer['center']) + np.clip(values, -1, 1) * normalizer['scale']).astype(np.float32)


MIN_MOTION_M = 0.02     # 方向余弦只在真实终点位移 >= 2 cm 的窗口上算（不动的窗口没有方向）


def endpoint_metrics(pred, truth, train_mean, dims=3):
    """pred[draws,N,16,7]、truth[N,16,7]（米）。终点（3.2 秒）位置误差 vs 不动/训练均值基线，以及方向余弦。"""
    p = np.asarray(pred)[..., -1, :dims]; y = np.asarray(truth)[:, -1, :dims]
    err = np.linalg.norm(p - y[None], axis=-1).mean()
    zero = np.linalg.norm(y, axis=-1).mean()
    mean = np.linalg.norm(np.asarray(train_mean)[-1, :dims][None] - y, axis=-1).mean()
    moving = np.linalg.norm(y, axis=-1) >= MIN_MOTION_M
    cos = (p[:, moving] * y[None, moving]).sum(-1) / (
        np.linalg.norm(p[:, moving], axis=-1) * np.linalg.norm(y[None, moving], axis=-1) + 1e-9)
    return {'endpoint_error_m': float(err), 'no_motion_error_m': float(zero), 'train_mean_error_m': float(mean),
            'ratio_to_no_motion': float(err / zero), 'ratio_to_train_mean': float(err / mean),
            'direction_cosine': float(cos.mean()), 'moving_windows': int(moving.sum()), 'windows': int(len(y)),
            'draws': int(p.shape[0]), 'dims': dims}


def prepare_pixels(raw_rgb):
    """与 viola_native_v1/native_data.prepare_pixels 相同：OpenGL 128 -> 翻一次 -> 224，CLIP 归一化。"""
    import torch
    import torch.nn.functional as F
    array = np.asarray(raw_rgb)
    if array.ndim == 3:
        array = array[None]
    if array.dtype != np.uint8 or array.shape[1:] != (IMAGE, IMAGE, 3):
        raise ValueError('Declared raw128 RGB required')
    pixels = torch.from_numpy(array[:, ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    pixels = F.interpolate(pixels, size=(224, 224), mode='bilinear', align_corners=False)
    mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
    std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
    return (pixels - mean) / std
