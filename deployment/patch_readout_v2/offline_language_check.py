"""离线检查：模型到底用不用语言指令？（本机，不仿真、不训练、不拟合任何LIBERO统计）

同一模型、同一采样种子，只换一样输入，看16步路径变化多大：
  换指令   画面/数值输入不变，指令换成另一个窗口(Bridge)或另一个任务(LIBERO)的不同指令
  换画面   指令/数值输入不变，画面换成另一个窗口/任务的画面
  种子底噪 输入全不变，只换采样种子
Bridge 64个开发窗口另有真值：比较"原指令"与"换指令"后的路径误差。
  如果模型真在用语言，换成错的指令后误差应明显变大。
Bridge 用本机v2缓存的原图版本和缓存的真实数值输入；LIBERO 用64个任务初始画面，数值输入中性
（current2=[0,0]、pose18=Bridge训练中位数、历史掩码0，与 offline_gate2 相同）。
每种交换做4个固定随机排列。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import online_policy as op  # noqa: E402
from cached_data import CachedBridge  # noqa: E402
from offline_gate2 import CLIP, DINO, MAPPING, MODELS, C8, libero_initial  # noqa: E402

CACHE = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
OUT = ROOT / 'reports/patch_readout_v2_241155/language_check.json'
SWAPS, SEED, NOISE_SEED = 4, 2024, 2025


def permutations(keys, n):
    """n个固定排列；每个位置换到的对象 key 必须不同（指令不同或任务不同）。"""
    rng = np.random.default_rng(20261102)
    out = []
    while len(out) < n:
        p = rng.permutation(len(keys))
        if all(keys[i] != keys[j] for i, j in enumerate(p)):
            out.append(p)
    return out


@torch.no_grad()
def paths(model, batch, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return model.predict8(batch, g, 'ddim', draws=8, average=True)[0].cpu().numpy()     # [B,16,8]


def take(batch, idx, keys):
    idx = torch.as_tensor(idx, device='cuda')
    return dict(batch, **{k: batch[k][idx] for k in keys})


def change_m(a, b):
    """两组路径逐航点位置差的平均长度(米)。"""
    return float(np.linalg.norm((a[..., :3] - b[..., :3]) * op.POSITION_DIVISOR, axis=-1).mean())


def error_m(pred, target, mask):
    d = np.linalg.norm((pred[..., :3] - target[..., :3]) * op.POSITION_DIVISOR, axis=-1)
    w = mask[..., 0]
    return float((d * w).sum() / w.sum())


def compare(model, batch, perms, truth=None):
    own = paths(model, batch, SEED)
    res = {'noise_floor_m': change_m(own, paths(model, batch, NOISE_SEED)),
           'text_swap_change_m': [], 'image_swap_change_m': []}
    if truth is not None:
        res.update(error_own_m=error_m(own, *truth), error_text_swap_m=[], error_image_swap_m=[],
                   error_zero_m=error_m(np.zeros_like(own), *truth))
    for p in perms:
        for kind, keys in (('text', ('text', 'text_mask')), ('image', ('visual',))):
            out = paths(model, take(batch, p, keys), SEED)
            res[f'{kind}_swap_change_m'].append(change_m(own, out))
            if truth is not None:
                res[f'error_{kind}_swap_m'].append(error_m(out, *truth))
    for k in [k for k, v in res.items() if isinstance(v, list)]:
        res[k] = float(np.mean(res[k]))
    res['text_over_image_change'] = res['text_swap_change_m'] / res['image_swap_change_m']
    return res


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    out = {'swaps': SWAPS, 'sampling': 'ddim10_x8_mean, common seed for own/swap', 'bridge': {}, 'libero': {}}

    # Bridge：只保留64个开发窗口，随后释放整份缓存的显存
    data = CachedBridge(CACHE, target='future_pose', grid=8, device='cuda')
    ids = data.eval_ids['validation']
    bridge = data.batch(ids)
    truth = (data.targets8[ids], data.masks8[ids])
    text_ids = data.text_index[torch.as_tensor(ids, device='cuda')].cpu().numpy()
    del data
    torch.cuda.empty_cache()
    bridge_perms = permutations(text_ids, SWAPS)
    out['bridge']['unique_instructions'] = int(len(set(text_ids.tolist())))
    for name, ckpt in MODELS.items():
        model, _ = op.load_model(ckpt)
        model = model.cuda().eval()
        out['bridge'][name] = compare(model, bridge, bridge_perms, truth)
        print('BRIDGE', name, json.dumps({k: round(v, 4) for k, v in out['bridge'][name].items()}), flush=True)
        del model
        torch.cuda.empty_cache()

    # LIBERO：64个任务初始画面，各自指令
    libero = libero_initial()
    mapping = json.loads(MAPPING.read_text(encoding='utf-8'))
    pose = torch.from_numpy(np.median(np.load(C8 / 'inputs.npz')['pose_features'][:10352], axis=0).astype(np.float32))
    task_keys = [s['text'] for s in libero]
    libero_perms = permutations(task_keys, SWAPS)
    out['libero']['tasks'] = [s['id'] for s in libero]
    for name, ckpt in MODELS.items():
        policy = op.load_policy(ckpt, clip_dir=CLIP, dino_dir=DINO, mapping=mapping, device='cuda', sampling_seed=1101)
        n = len(libero)
        texts = [policy._text(s['text']) for s in libero]
        batch = {'visual': torch.cat([policy._visual(s['rgb']) for s in libero]),
                 'text': torch.cat([t for t, _ in texts]), 'text_mask': torch.cat([m for _, m in texts]),
                 'current2': torch.zeros(n, 2, device='cuda'), 'pose18': pose[None].repeat(n, 1).cuda(),
                 'state_delta': torch.zeros(n, 6, device='cuda'), 'state_delta_mask': torch.zeros(n, device='cuda'),
                 'prev_command': torch.zeros(n, 7, device='cuda'), 'prev_command_mask': torch.zeros(n, device='cuda')}
        out['libero'][name] = compare(policy.model, batch, libero_perms)
        print('LIBERO', name, json.dumps({k: round(v, 4) for k, v in out['libero'][name].items()}), flush=True)
        del policy
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('LANGUAGE_CHECK_WRITTEN', OUT)


if __name__ == '__main__':
    main()
