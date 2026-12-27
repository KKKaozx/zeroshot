"""补充检查：最简单的线性模型（岭回归）在冻结特征上能不能过第 1 关。规则见 docs/SEPARATE_FIT_CROSS_PLAN_20261103.md。

两步（zeroshot-gpu 环境）：
  python tools/linear_probe_separate_fit_20261103.py --encode bridge   # 本机 GPU 算特征，每个数据集一次
  python tools/linear_probe_separate_fit_20261103.py --fit             # CPU 岭回归 + 打分，写 result.json
输出：reports/separate_fit_linear_probe_20261103/{features/<ds>.npz, result.json}；已存在的特征文件不覆盖。
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'deployment/separate_fit_v1'
OUT = ROOT / 'reports/separate_fit_linear_probe_20261103'
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'
CLIP = Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41')
JOBS = {'bridge': 243773, 'fractal': 243775, 'bc_z': 243776, 'language_table': 243777, 'fanuc': 243778}
HZ = {'bridge': 5, 'fractal': 3, 'bc_z': 10, 'language_table': 5, 'fanuc': 10}
ALPHAS = 10.0 ** np.arange(1, 7)
FOLDS, SEED, GATE = 5, 42, 0.9
sys.path.insert(0, str(PKG))


def encode(ds):
    import torch
    from transformers import CLIPTextModel, CLIPTextConfig
    import train as T
    from frozen_encoders import restore_text
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    from separate_fit_data import prepare_pixels
    path = OUT / 'features' / f'{ds}.npz'
    if path.exists(): raise SystemExit('exists, not overwriting: ' + str(path))
    adm, text_state = T.admit(ROOT, ds, dino_assets=str(DINO), clip_assets=str(CLIP))
    z = np.load(PKG / 'data' / ds / 'inputs.npz')
    ids, mask = z['input_ids'], z['attention_mask']
    config = CLIPTextConfig.from_dict(json.loads((PKG / 'text_config.json').read_text(encoding='utf-8'))); config._attn_implementation = 'eager'
    text = restore_text(CLIPTextModel(config), text_state).cuda().eval()
    with torch.no_grad():
        hidden = text(input_ids=torch.as_tensor(ids, device='cuda'), attention_mask=torch.as_tensor(mask, device='cuda')).last_hidden_state.float().cpu().numpy()
    m = mask[..., None].astype(np.float32)
    language = np.concatenate([(hidden * m).sum(1) / m.sum(1), hidden[np.arange(len(ids)), ids.argmax(1)]], -1)  # 有效词平均 + 结束符
    del text, text_state; torch.cuda.empty_cache()
    vision = FrozenDinoVision(dino_config(str(DINO))).cuda().requires_grad_(False).eval()
    images = z['images']; visual = np.empty((len(images), 6 * 1024), np.float16); t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(images), 32):
            h = vision(pixel_values=prepare_pixels(images[start:start + 32]).cuda()).last_hidden_state.float()
            grid = h[:, 1:].reshape(len(h), 16, 16, 1024)
            quads = [grid[:, a:a + 8, b:b + 8].mean((1, 2)) for a in (0, 8) for b in (0, 8)]
            visual[start:start + len(h)] = torch.cat([h[:, 0], h[:, 1:].mean(1)] + quads, -1).cpu().numpy()
            if start % 3200 == 0: print(ds, start, len(images), '%.0fs' % (time.time() - t0), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, visual=visual, language=language.astype(np.float16), text_index=z['text_index'], split=z['split'],
             episode_id=z['episode_id'], endpoint=z['raw_targets'][:, -1, :3].astype(np.float32))
    print('wrote', path, '%.0fs' % (time.time() - t0))


def ridge_path(X, Y, alphas):
    """返回每个 alpha 的权重；X、Y 已中心化。"""
    vals, vecs = np.linalg.eigh(X.T @ X); proj = vecs.T @ (X.T @ Y)
    return [vecs @ (proj / (vals + a)[:, None]) for a in alphas]


def fit_one(F, y, train, groups):
    mu, sd = F[train].mean(0), F[train].std(0) + 1e-6
    X = (F - mu) / sd; ym = y[train].mean(0)
    episodes = np.unique(groups[train]); rng = np.random.default_rng(SEED); fold_of = dict(zip(rng.permutation(episodes), np.arange(len(episodes)) % FOLDS))
    fold = np.array([fold_of[g] for g in groups[train]]); Xt, yt = X[train], y[train]; cv = np.zeros(len(ALPHAS))
    for k in range(FOLDS):
        a, b = fold != k, fold == k; xm, mm = Xt[a].mean(0), yt[a].mean(0)
        for i, W in enumerate(ridge_path(Xt[a] - xm, yt[a] - mm, ALPHAS)):
            cv[i] += np.linalg.norm((Xt[b] - xm) @ W + mm - yt[b], axis=1).sum()
    best = int(np.argmin(cv)); W = ridge_path(Xt - Xt.mean(0), yt - ym, [ALPHAS[best]])[0]
    return (X - Xt.mean(0)) @ W + ym, float(ALPHAS[best]), (cv / len(yt)).round(4).tolist()


def scores(pred, truth, mean, rows):
    err = np.linalg.norm(pred[rows] - truth[rows], axis=1).mean()
    nm = np.linalg.norm(truth[rows], axis=1).mean(); tm = np.linalg.norm(truth[rows] - mean, axis=1).mean()
    return {'endpoint_error_m': float(err), 'no_motion_error_m': float(nm), 'train_mean_error_m': float(tm),
            'ratio_to_no_motion': float(err / nm), 'ratio_to_train_mean': float(err / tm), 'frames': int(len(rows))}


def fit():
    result = {'rule': 'docs/SEPARATE_FIT_CROSS_PLAN_20261103.md 补充检查', 'gate': GATE, 'alphas': ALPHAS.tolist(), 'datasets': {}}
    for ds, job in JOBS.items():
        f = np.load(OUT / 'features' / f'{ds}.npz'); y = f['endpoint'].astype(np.float64)
        train, held = np.flatnonzero(f['split'] == 0), np.flatnonzero(f['split'] == 1)
        visual = f['visual'].astype(np.float64); both = np.concatenate([visual, f['language'].astype(np.float64)[f['text_index']]], 1)
        windows = np.load(ROOT / f'reports/separate_fit_{ds}_{job}/predictions.npz')['heldout_indices']
        r = {}
        for name, F in (('image_and_text', both), ('image_only', visual)):
            pred, alpha, cv = fit_one(F, y, train, f['episode_id']); mean = y[train].mean(0)
            r[name] = {'alpha': alpha, 'cv_error_m': cv, 'train': scores(pred, y, mean, train), 'heldout_all': scores(pred, y, mean, held),
                       'heldout_128_windows': scores(pred, y, mean, windows)}
        h = r['image_and_text']['heldout_all']
        r['passes_gate'] = bool(h['ratio_to_no_motion'] < GATE and h['ratio_to_train_mean'] < GATE)
        result['datasets'][ds] = r
        print(ds, 'alpha', r['image_and_text']['alpha'], 'heldout no-motion %.3f train-mean %.3f' % (h['ratio_to_no_motion'], h['ratio_to_train_mean']),
              '| image-only %.3f' % r['image_only']['heldout_all']['ratio_to_no_motion'],
              '| train %.3f' % r['image_and_text']['train']['ratio_to_no_motion'], '| pass', r['passes_gate'], flush=True)
    (OUT / 'result.json').write_text(json.dumps(result, indent=1), encoding='utf-8'); print('wrote', OUT / 'result.json')


def horizons():
    """补充检查 2：同样的岭回归，目标换成 0.4/0.8/1.6/3.2 秒后的位移。写 horizons.json。"""
    steps = {0.4: 1, 0.8: 3, 1.6: 7, 3.2: 15}; result = {'rule': 'docs/SEPARATE_FIT_CROSS_PLAN_20261103.md 补充检查 2', 'datasets': {}}
    for ds in JOBS:
        f = np.load(OUT / 'features' / f'{ds}.npz'); raw = np.load(PKG / 'data' / ds / 'inputs.npz')['raw_targets']
        if not np.allclose(raw[:, -1, :3], f['endpoint']): raise ValueError('features/inputs row mismatch ' + ds)
        train, held = np.flatnonzero(f['split'] == 0), np.flatnonzero(f['split'] == 1)
        F = np.concatenate([f['visual'].astype(np.float64), f['language'].astype(np.float64)[f['text_index']]], 1); r = {}
        for sec, i in steps.items():
            y = raw[:, i, :3].astype(np.float64); pred, alpha, _ = fit_one(F, y, train, f['episode_id'])
            r[str(sec)] = dict(scores(pred, y, y[train].mean(0), held), alpha=alpha)
        result['datasets'][ds] = r
        print(ds, ' '.join('%ss: %.3f/%.3f' % (s, v['ratio_to_no_motion'], v['ratio_to_train_mean']) for s, v in r.items()), flush=True)
    (OUT / 'horizons.json').write_text(json.dumps(result, indent=1), encoding='utf-8'); print('wrote', OUT / 'horizons.json')


def past_motion(z, ds):
    """上一个采样帧的第 1 个标签点（只用过去）；示教第一帧记 0。"""
    stride = max(1, round(HZ[ds] / 5)); key = {(a, b): i for i, (a, b) in enumerate(zip(z['episode_id'], z['obs_index']))}
    prev = np.array([key.get((a, b - stride), -1) for a, b in zip(z['episode_id'], z['obs_index'])])
    if not np.all((prev >= 0) | (z['obs_index'] == 0)): raise ValueError('missing previous frame inside an episode ' + ds)
    return np.where(prev[:, None] >= 0, z['raw_targets'][np.maximum(prev, 0), 0, :3], 0).astype(np.float64), float((prev < 0).mean())


def history():
    """补充检查 3：A 冻结特征 / B 过去 0.2 秒移动 / C B 加冻结特征岭回归拟合残差。写 history.json。"""
    steps = {0.4: 1, 0.8: 3, 1.6: 7, 3.2: 15}; result = {'rule': 'docs/SEPARATE_FIT_CROSS_PLAN_20261103.md 补充检查 3', 'datasets': {}}
    for ds in JOBS:
        f = np.load(OUT / 'features' / f'{ds}.npz'); z = np.load(PKG / 'data' / ds / 'inputs.npz'); raw = z['raw_targets']
        if not np.allclose(raw[:, -1, :3], f['endpoint']): raise ValueError('features/inputs row mismatch ' + ds)
        train, held = np.flatnonzero(f['split'] == 0), np.flatnonzero(f['split'] == 1)
        F = np.concatenate([f['visual'].astype(np.float64), f['language'].astype(np.float64)[f['text_index']]], 1)
        past, no_prev = past_motion(z, ds); P = np.concatenate([past, np.ones((len(past), 1))], 1); r = {'frames_without_previous': no_prev}
        for sec, i in steps.items():
            y = raw[:, i, :3].astype(np.float64); mean = y[train].mean(0)
            a = fit_one(F, y, train, f['episode_id'])[0]
            b = P @ np.linalg.lstsq(P[train], y[train], rcond=None)[0]
            c_res, alpha, _ = fit_one(F, y - b, train, f['episode_id'])
            r[str(sec)] = {name: scores(p, y, mean, held) for name, p in (('A_features', a), ('B_past_motion', b), ('C_past_plus_features', b + c_res))}
            r[str(sec)]['C_alpha'] = alpha
        result['datasets'][ds] = r
        print(ds, ' | '.join('%ss A %.3f B %.3f C %.3f' % (s, v['A_features']['ratio_to_no_motion'], v['B_past_motion']['ratio_to_no_motion'],
                                                          v['C_past_plus_features']['ratio_to_no_motion']) for s, v in r.items() if s in ('0.4', '3.2')), flush=True)
    (OUT / 'history.json').write_text(json.dumps(result, indent=1), encoding='utf-8'); print('wrote', OUT / 'history.json')


def two_frame():
    """补充检查 4：D = A 的特征 + 当前帧与上一帧图像特征之差（第一帧记 0）。只算 0.4/3.2 秒，写 two_frame.json。"""
    steps = {0.4: 1, 3.2: 15}; result = {'rule': 'docs/SEPARATE_FIT_CROSS_PLAN_20261103.md 补充检查 4', 'datasets': {}}
    for ds in JOBS:
        f = np.load(OUT / 'features' / f'{ds}.npz'); z = np.load(PKG / 'data' / ds / 'inputs.npz'); raw = z['raw_targets']
        if not np.allclose(raw[:, -1, :3], f['endpoint']): raise ValueError('features/inputs row mismatch ' + ds)
        stride = max(1, round(HZ[ds] / 5)); key = {(a, b): i for i, (a, b) in enumerate(zip(z['episode_id'], z['obs_index']))}
        prev = np.array([key.get((a, b - stride), -1) for a, b in zip(z['episode_id'], z['obs_index'])])
        if not np.all((prev >= 0) | (z['obs_index'] == 0)): raise ValueError('missing previous frame inside an episode ' + ds)
        visual = f['visual'].astype(np.float64)
        diff = np.where(prev[:, None] >= 0, visual - visual[np.maximum(prev, 0)], 0)
        F = np.concatenate([visual, f['language'].astype(np.float64)[f['text_index']], diff], 1); del visual, diff
        train, held = np.flatnonzero(f['split'] == 0), np.flatnonzero(f['split'] == 1); r = {}
        for sec, i in steps.items():
            y = raw[:, i, :3].astype(np.float64); pred, alpha, _ = fit_one(F, y, train, f['episode_id'])
            r[str(sec)] = dict(scores(pred, y, y[train].mean(0), held), alpha=alpha)
            print(ds, '%ss D %.3f/%.3f alpha %g' % (sec, r[str(sec)]['ratio_to_no_motion'], r[str(sec)]['ratio_to_train_mean'], alpha), flush=True)
        result['datasets'][ds] = r
        (OUT / 'two_frame.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print('wrote', OUT / 'two_frame.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--encode', choices=list(JOBS)); g.add_argument('--fit', action='store_true'); g.add_argument('--horizons', action='store_true'); g.add_argument('--history', action='store_true'); g.add_argument('--two-frame', action='store_true')
    a = ap.parse_args()
    encode(a.encode) if a.encode else horizons() if a.horizons else history() if a.history else two_frame() if a.two_frame else fit()
